"""
run.py – Main entry point for the spatial-gamma dehazing experiment.
"""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')          # headless backend
import matplotlib.pyplot as plt

from dataset  import find_pairs, train_val_split, HazeDataset
from model    import GammaUNet
from train    import train
from evaluate import (
    evaluate_baseline,
    evaluate_model,
    save_visual_comparison,
    print_results_table,
)


# seed for reproducisblilty
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Argument parser

def get_args():
    p = argparse.ArgumentParser(
        description="Spatial Gamma Map Dehazing – full experiment pipeline"
    )

    # ── Dataset ──────────────────────────────────────────────────────────────
    p.add_argument('--data_root',  required=True,  help="Root directory of NH-HAZE dataset")
    p.add_argument('--hazy_dir',   default='hazy', help="Subdirectory with hazy images")
    p.add_argument('--gt_dir',     default='GT',   help="Subdirectory with GT images")
    p.add_argument('--val_frac',   type=float, default=0.18,
                   help="Fraction of pairs used for validation (default 0.18 → ~10/55)")

    # ── Model ────────────────────────────────────────────────────────────────
    p.add_argument('--base_ch',    type=int,   default=32,  help="U-Net base channel width")
    p.add_argument('--gamma_min',  type=float, default=0.4, help="Minimum gamma value")
    p.add_argument('--gamma_max',  type=float, default=2.5, help="Maximum gamma value")

    # ── Training ─────────────────────────────────────────────────────────────
    p.add_argument('--epochs',       type=int,   default=120)
    p.add_argument('--batch_size',   type=int,   default=8)
    p.add_argument('--patch_size',   type=int,   default=256)
    p.add_argument('--lr',           type=float, default=3e-4)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--loss_alpha',   type=float, default=0.84,
                   help="Weight of L1 in combined L1 + (1-SSIM) loss")
    p.add_argument('--num_workers',  type=int,   default=4)
    p.add_argument('--save_every',   type=int,   default=20)

    # ── DCP hyper-parameters ────────────────────────────────────────────────
    p.add_argument('--dcp_patch',       type=int,   default=15,   help="Dark channel patch size")
    p.add_argument('--dcp_omega',       type=float, default=0.95, help="Haze removal strength")
    p.add_argument('--dcp_t_min',       type=float, default=0.1,  help="Min transmission")
    p.add_argument('--guided_radius',   type=int,   default=40)
    p.add_argument('--guided_eps',      type=float, default=1e-3)

    # ── Mode ─────────────────────────────────────────────────────────────────
    p.add_argument('--eval_only',  action='store_true', help="Skip training, evaluate only")
    p.add_argument('--checkpoint', default=None,        help="Path to checkpoint to load")
    p.add_argument('--output_dir', default='runs/gamma_unet', help="Where to save runs")
    p.add_argument('--save_images', action='store_true', help="Save dehazed image outputs")

    # ── Misc ─────────────────────────────────────────────────────────────────
    p.add_argument('--seed',   type=int, default=42)
    p.add_argument('--device', default='auto', help="'auto', 'cuda', 'cpu', 'cuda:1' etc.")

    return p.parse_args()


# Plotting helpers

def plot_training_curves(history: dict, save_path: str):
    """Save PSNR and loss curves to PNG."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    metrics = ['loss', 'psnr', 'ssim']
    titles  = ['Combined Loss', 'PSNR (dB)', 'SSIM']

    for ax, key, title in zip(axes, metrics, titles):
        train_vals = [m[key] for m in history['train']]
        val_vals   = [m[key] for m in history['val'  ]]
        epochs = range(1, len(train_vals) + 1)
        ax.plot(epochs, train_vals, label='train', linewidth=1.5)
        ax.plot(epochs, val_vals,   label='val',   linewidth=1.5)
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"  ✓ Training curves saved → {save_path}")


# Main

def main():
    args = get_args()
    set_seed(args.seed)

    # ── Device ───────────────────────────────────────────────────────────────
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    print(f"\n{'='*60}")
    print(f"  Spatial Gamma Map Dehazing Experiment")
    print(f"  Device    : {device}")
    if device.type == 'cuda':
        print(f"  GPU       : {torch.cuda.get_device_name(0)}")
    print(f"  Data root : {args.data_root}")
    print(f"{'='*60}")

    # ── DCP kwargs ───────────────────────────────────────────────────────────
    dcp_kw = dict(
        patch_size    = args.dcp_patch,
        omega         = args.dcp_omega,
        t_min         = args.dcp_t_min,
        guided_radius = args.guided_radius,
        guided_eps    = args.guided_eps,
    )

    # ── Find image pairs ─────────────────────────────────────────────────────
    hazy_dir = os.path.join(args.data_root, args.hazy_dir)
    gt_dir   = os.path.join(args.data_root, args.gt_dir)

    assert os.path.isdir(hazy_dir), f"Hazy dir not found: {hazy_dir}"
    assert os.path.isdir(gt_dir),   f"GT dir not found:   {gt_dir}"

    all_pairs = find_pairs(hazy_dir, gt_dir)
    print(f"\n  Found {len(all_pairs)} image pairs")

    train_pairs, val_pairs = train_val_split(all_pairs, val_frac=args.val_frac)
    print(f"  Split: {len(train_pairs)} train / {len(val_pairs)} val")

    # ── Output dir ───────────────────────────────────────────────────────────
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Baseline ─────────────────────────────────────────────────────────────
    baseline_out = str(out / 'baseline_images') if args.save_images else None
    baseline_results = evaluate_baseline(
        val_pairs,
        dcp_kwargs  = dcp_kw,
        output_dir  = baseline_out,
    )
    with open(out / 'baseline_results.json', 'w') as f:
        json.dump(baseline_results, f, indent=2)

    # ── U-Net: train or load ─────────────────────────────────────────────────
    if args.eval_only:
        # Load model from checkpoint
        assert args.checkpoint, "--checkpoint required with --eval_only"
        model = GammaUNet(
            base_ch   = args.base_ch,
            gamma_min = args.gamma_min,
            gamma_max = args.gamma_max,
        ).to(device)
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt['model'])
        print(f"\n  Loaded model from {args.checkpoint}  (epoch {ckpt.get('epoch','?')})")
        history = None

    else:
        # Build datasets
        train_ds = HazeDataset(
            train_pairs,
            patch_size = args.patch_size,
            augment    = True,
            full_res   = False,
            dcp_kwargs = dcp_kw,
        )
        val_ds = HazeDataset(
            val_pairs,
            patch_size = args.patch_size,
            augment    = False,
            full_res   = True,     # full resolution for fair evaluation
            dcp_kwargs = dcp_kw,
        )

        model, history = train(
            train_ds,
            val_ds,
            base_ch      = args.base_ch,
            gamma_min    = args.gamma_min,
            gamma_max    = args.gamma_max,
            epochs       = args.epochs,
            batch_size   = args.batch_size,
            lr           = args.lr,
            weight_decay = args.weight_decay,
            loss_alpha   = args.loss_alpha,
            output_dir   = args.output_dir,
            save_every   = args.save_every,
            num_workers  = args.num_workers,
            device       = args.device,
        )

        # Load best model for evaluation
        best_ckpt = out / 'best_model.pth'
        if best_ckpt.exists():
            model.load_state_dict(torch.load(best_ckpt, map_location=device)['model'])
            print("\n  Loaded best model for final evaluation")

        # Plot curves
        if history:
            plot_training_curves(history, str(out / 'training_curves.png'))

    # ── Final evaluation of U-Net ─────────────────────────────────────────────
    model.eval()
    unet_out = str(out / 'unet_images') if args.save_images else None
    unet_results = evaluate_model(
        model,
        val_pairs,
        device     = device,
        dcp_kwargs = dcp_kw,
        output_dir = unet_out,
    )
    with open(out / 'unet_results.json', 'w') as f:
        json.dump(unet_results, f, indent=2)

    # ── Results table ────────────────────────────────────────────────────────
    print_results_table(baseline_results, unet_results)

    # ── Visual comparisons ───────────────────────────────────────────────────
    if args.save_images:
        comp_dir = out / 'comparisons'
        comp_dir.mkdir(exist_ok=True)
        for hazy_path, gt_path in val_pairs[:5]:   # first 5 pairs
            name = Path(hazy_path).stem.replace('_hazy', '')
            save_visual_comparison(
                hazy_path, gt_path, model, device,
                save_path  = str(comp_dir / f'{name}_comparison.png'),
                dcp_kwargs = dcp_kw,
            )

    print(f"\n  All outputs saved to: {out.resolve()}\n")


if __name__ == '__main__':
    main()