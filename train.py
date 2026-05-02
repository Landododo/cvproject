# actual training loop of the model

import os
import time
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.cuda.amp import GradScaler, autocast

from model  import GammaUNet
from losses import DehazeLoss, psnr, ssim


# Checkpoint helpers

def save_checkpoint(state: dict, path: str):
    torch.save(state, path)
    print(f"  [ckpt] saved -> {path}")


def load_checkpoint(path: str, model, optimizer=None, scheduler=None, scaler=None):
    ckpt = torch.load(path, map_location='cpu')
    model.load_state_dict(ckpt['model'])
    if optimizer  and 'optimizer'  in ckpt: optimizer.load_state_dict(ckpt['optimizer'])
    if scheduler  and 'scheduler'  in ckpt: scheduler.load_state_dict(ckpt['scheduler'])
    if scaler     and 'scaler'     in ckpt: scaler.load_state_dict(ckpt['scaler'])
    print(f"  [ckpt] loaded {path}  (epoch {ckpt.get('epoch','?')})")
    return ckpt.get('epoch', 0), ckpt.get('best_val_loss', float('inf'))


# One epoch

def run_epoch(model, loader, criterion, optimizer, scheduler, scaler,
              device, train=True, grad_clip=1.0):
    model.train(train)
    use_amp = (device.type == 'cuda')
    ctx = torch.enable_grad() if train else torch.no_grad()

    total_loss = total_psnr = total_ssim = 0.0
    n = 0

    with ctx:
        for hazy, dcp, gt in loader:
            hazy = hazy.to(device, non_blocking=True)
            dcp  = dcp .to(device, non_blocking=True)
            gt   = gt  .to(device, non_blocking=True)

            with autocast(enabled=use_amp):
                gamma_map = model(hazy, dcp)          # v2: needs both inputs
                pred      = GammaUNet.apply_gamma(dcp, gamma_map)
                loss      = criterion(pred, gt)

            if train:
                optimizer.zero_grad(set_to_none=True)
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                scheduler.step()

            with torch.no_grad():
                total_loss += loss.item()
                total_psnr += psnr(pred.detach().float(), gt.float()).item()
                total_ssim += ssim(pred.detach().float(), gt.float()).item()
                n += 1

    return {'loss': total_loss/n, 'psnr': total_psnr/n, 'ssim': total_ssim/n}


# Main training function

def train(
    train_dataset,
    val_dataset,
    *,
    base_ch=32, gamma_min=0.4, gamma_max=2.5,
    epochs=120, batch_size=8, lr=3e-4, weight_decay=1e-4,
    loss_alpha=0.60, loss_beta=0.20, loss_gamma_p=0.20,
    use_perceptual=True,
    grad_clip=1.0,
    output_dir='runs/gamma_unet',
    resume=None,
    save_every=10,
    num_workers=4,
    device='auto',
):
    if device == 'auto':
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        dev = torch.device(device)

    print(f"\n{'='*60}")
    print(f"  Training GammaUNet v2")
    print(f"  Device : {dev}")
    if dev.type == 'cuda':
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  Epochs : {epochs}  |  batch={batch_size}  |  lr={lr}")
    print(f"{'='*60}\n")

    # Dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=(dev.type=='cuda'), drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False,
        num_workers=num_workers, pin_memory=(dev.type=='cuda'),
    )

    # Model
    model = GammaUNet(base_ch=base_ch, gamma_min=gamma_min, gamma_max=gamma_max).to(dev)
    print(f"  Parameters : {model.count_parameters():,}")

    # Optimiser + scheduler
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = OneCycleLR(
        optimizer,
        max_lr           = lr,
        steps_per_epoch  = len(train_loader),
        epochs           = epochs,
        pct_start        = 0.1,
        anneal_strategy  = 'cos',
        div_factor       = 25,       # initial lr = max_lr / 25
        final_div_factor = 1000,     # final  lr = max_lr / (25 * 1000) → very low
    )
    criterion = DehazeLoss(
        alpha=loss_alpha, beta=loss_beta, gamma_p=loss_gamma_p,
        use_perceptual=use_perceptual,
    ).to(dev)
    scaler = GradScaler(enabled=(dev.type == 'cuda'))

    start_epoch   = 0
    best_val_loss = float('inf')
    if resume:
        start_epoch, best_val_loss = load_checkpoint(resume, model, optimizer, scheduler, scaler)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    history = {'train': [], 'val': []}

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        tr = run_epoch(model, train_loader, criterion, optimizer, scheduler,
                       scaler, dev, train=True,  grad_clip=grad_clip)
        vl = run_epoch(model, val_loader,   criterion, optimizer, scheduler,
                       scaler, dev, train=False, grad_clip=grad_clip)
        elapsed = time.time() - t0
        lr_now  = scheduler.get_last_lr()[0]

        history['train'].append(tr)
        history['val'  ].append(vl)

        print(
            f"Ep {epoch+1:>3}/{epochs} | {elapsed:.0f}s | lr={lr_now:.1e} | "
            f"Train loss={tr['loss']:.4f} PSNR={tr['psnr']:.2f} SSIM={tr['ssim']:.4f} | "
            f"Val   loss={vl['loss']:.4f} PSNR={vl['psnr']:.2f} SSIM={vl['ssim']:.4f}"
        )

        if (epoch+1) % save_every == 0:
            save_checkpoint(
                {'epoch': epoch+1, 'model': model.state_dict(),
                 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                 'scaler': scaler.state_dict(), 'best_val_loss': best_val_loss},
                str(out / f'checkpoint_epoch{epoch+1:04d}.pth')
            )

        if vl['loss'] < best_val_loss:
            best_val_loss = vl['loss']
            save_checkpoint(
                {'epoch': epoch+1, 'model': model.state_dict(),
                 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                 'scaler': scaler.state_dict(), 'best_val_loss': best_val_loss},
                str(out / 'best_model.pth')
            )

    with open(out / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)
    print(f"\nHistory saved -> {out/'history.json'}")
    return model, history