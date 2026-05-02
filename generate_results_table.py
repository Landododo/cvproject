"""
generate_results_table.py

Generates the quantitative comparison table for the paper.
this is where i got table 2
"""

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dark_channel import dehaze, apply_gamma
from dataset      import find_pairs, train_val_split
from losses       import ssim as ssim_fn
from model        import GammaUNet


def psnr_np(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2)
    return float(10.0 * np.log10(1.0 / (mse + 1e-10))) if mse > 1e-10 else 100.0


def ssim_np(pred: np.ndarray, gt: np.ndarray) -> float:
    p = torch.from_numpy(pred.transpose(2, 0, 1)).unsqueeze(0).float()
    g = torch.from_numpy(gt  .transpose(2, 0, 1)).unsqueeze(0).float()
    return float(ssim_fn(p, g, window_size=11))


def load_rgb(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0



def eval_image(hazy_path: str, gt_path: str,
               model: GammaUNet, device: torch.device,
               gamma_values: list, dcp_kw: dict) -> dict:
    """
    Run all three methods on a single image pair.
    Returns a dict of metrics for each method.
    """
    name = Path(hazy_path).stem
    hazy = load_rgb(hazy_path)
    gt   = load_rgb(gt_path)

    # ── DCP ──────────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    dcp, _, _ = dehaze(hazy, **dcp_kw)
    dcp_ms = (time.perf_counter() - t0) * 1000

    psnr_dcp = psnr_np(dcp, gt)
    ssim_dcp = ssim_np(dcp, gt)

    # ── DCP + uniform gamma (oracle sweep) ───────────────────────────────────
    t0 = time.perf_counter()
    best_psnr_uni = -1.0
    best_ssim_uni =  0.0
    best_gamma    =  1.0

    for g in gamma_values:
        img = apply_gamma(dcp, g)
        p   = psnr_np(img, gt)
        if p > best_psnr_uni:
            best_psnr_uni = p
            best_ssim_uni = ssim_np(img, gt)
            best_gamma    = g
    uni_ms = (time.perf_counter() - t0) * 1000

    # ── Spatial gamma U-Net ───────────────────────────────────────────────────
    hazy_t = torch.from_numpy(hazy.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
    dcp_t  = torch.from_numpy(dcp .transpose(2, 0, 1)).unsqueeze(0).float().to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        gamma_map = model(hazy_t, dcp_t)
        pred_t    = GammaUNet.apply_gamma(dcp_t, gamma_map)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    net_ms = (time.perf_counter() - t0) * 1000

    pred_np  = pred_t.squeeze(0).cpu().numpy().transpose(1, 2, 0).clip(0, 1)
    psnr_net = psnr_np(pred_np, gt)
    ssim_net = ssim_np(pred_np, gt)

    return {
        'name':           name,
        # DCP only
        'psnr_dcp':       psnr_dcp,
        'ssim_dcp':       ssim_dcp,
        'ms_dcp':         dcp_ms,
        # Uniform gamma
        'psnr_uni':       best_psnr_uni,
        'ssim_uni':       best_ssim_uni,
        'best_gamma':     best_gamma,
        'ms_uni':         dcp_ms + uni_ms,
        # Spatial gamma (ours)
        'psnr_net':       psnr_net,
        'ssim_net':       ssim_net,
        'ms_net':         dcp_ms + net_ms,
    }


# ---------------------------------------------------------------------------
# Table printing
# ---------------------------------------------------------------------------

def print_per_image_table(rows: list):
    """Print a per-image breakdown of all three methods."""
    w = 26
    print("\n" + "=" * 95)
    print(f"  {'Image':<{w}} {'PSNR':>7}  {'SSIM':>6}  |  {'PSNR':>7}  {'SSIM':>6}  |  {'PSNR':>7}  {'SSIM':>6}")
    print(f"  {'':<{w}} {'DCP':>7}  {'DCP':>6}  |  {'Unif-γ':>7}  {'Unif-γ':>6}  |  {'Ours':>7}  {'Ours':>6}")
    print("-" * 95)
    for r in rows:
        print(
            f"  {r['name']:<{w}}"
            f"  {r['psnr_dcp']:>7.2f}  {r['ssim_dcp']:>6.4f}  |"
            f"  {r['psnr_uni']:>7.2f}  {r['ssim_uni']:>6.4f}  |"
            f"  {r['psnr_net']:>7.2f}  {r['ssim_net']:>6.4f}"
        )
    print("=" * 95)


def print_summary_table(rows: list):
    """Print the averaged summary table (matches paper Table 1)."""
    def avg(key): return float(np.mean([r[key] for r in rows]))

    psnr_dcp = avg('psnr_dcp'); ssim_dcp = avg('ssim_dcp')
    psnr_uni = avg('psnr_uni'); ssim_uni = avg('ssim_uni')
    psnr_net = avg('psnr_net'); ssim_net = avg('ssim_net')
    ms_net   = avg('ms_net')

    print("\n" + "=" * 60)
    print("  SUMMARY — averaged over validation set")
    print("=" * 60)
    print(f"  {'Method':<35} {'PSNR (dB)':>9} {'SSIM':>8}")
    print("-" * 60)
    print(f"  {'DCP only':<35} {psnr_dcp:>9.2f} {ssim_dcp:>8.4f}")
    print(f"  {'DCP + Uniform γ (oracle)':<35} {psnr_uni:>9.2f} {ssim_uni:>8.4f}")
    print(f"  {'DCP + Spatial γ U-Net (ours)':<35} {psnr_net:>9.2f} {ssim_net:>8.4f}")
    print("-" * 60)
    d1p = psnr_net - psnr_dcp; d1s = ssim_net - ssim_dcp
    d2p = psnr_net - psnr_uni; d2s = ssim_net - ssim_uni
    print(f"  {'Δ vs DCP only':<35} {('+' if d1p>=0 else '')+f'{d1p:.2f}':>9}"
          f" {('+' if d1s>=0 else '')+f'{d1s:.4f}':>8}")
    print(f"  {'Δ vs Uniform γ (oracle)':<35} {('+' if d2p>=0 else '')+f'{d2p:.2f}':>9}"
          f" {('+' if d2s>=0 else '')+f'{d2s:.4f}':>8}")
    print("=" * 60)
    print(f"\n  Average inference latency (DCP + U-Net): {ms_net:.0f} ms/image")

    return {
        'psnr_dcp': psnr_dcp, 'ssim_dcp': ssim_dcp,
        'psnr_uni': psnr_uni, 'ssim_uni': ssim_uni,
        'psnr_net': psnr_net, 'ssim_net': ssim_net,
        'ms_net':   ms_net,
    }



# ---------------------------------------------------------------------------
# Save CSV
# ---------------------------------------------------------------------------

def save_csv(rows: list, path: str):
    fields = ['name',
              'psnr_dcp', 'ssim_dcp',
              'psnr_uni', 'ssim_uni', 'best_gamma',
              'psnr_net', 'ssim_net',
              'ms_dcp', 'ms_uni', 'ms_net']
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print(f"  [csv] per-image results saved -> {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def get_args():
    p = argparse.ArgumentParser(description="Generate quantitative results table")
    p.add_argument('--data_root',   required=True)
    p.add_argument('--hazy_dir',    default='hazy')
    p.add_argument('--gt_dir',      default='ground_truth')
    p.add_argument('--checkpoint',  required=True, help="Path to best_model.pth")
    p.add_argument('--base_ch',     type=int,   default=32)
    p.add_argument('--gamma_min',   type=float, default=0.4)
    p.add_argument('--gamma_max',   type=float, default=2.5)
    p.add_argument('--gamma_step',  type=float, default=0.1)
    p.add_argument('--val_frac',    type=float, default=0.18)
    p.add_argument('--output_dir',  default='results')
    p.add_argument('--device',      default='auto')
    # DCP kwargs
    p.add_argument('--dcp_patch',     type=int,   default=15)
    p.add_argument('--dcp_omega',     type=float, default=0.95)
    p.add_argument('--dcp_t_min',     type=float, default=0.1)
    p.add_argument('--guided_radius', type=int,   default=40)
    p.add_argument('--guided_eps',    type=float, default=1e-3)
    return p.parse_args()


def main():
    args = get_args()

    # Device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"\n  Device : {device}")

    # DCP settings
    dcp_kw = dict(
        patch_size    = args.dcp_patch,
        omega         = args.dcp_omega,
        t_min         = args.dcp_t_min,
        guided_radius = args.guided_radius,
        guided_eps    = args.guided_eps,
    )

    # Gamma sweep values
    n_steps      = round((args.gamma_max - args.gamma_min) / args.gamma_step)
    gamma_values = [round(args.gamma_min + args.gamma_step * i, 2)
                    for i in range(n_steps + 1)]

    # Dataset — reproduce the exact same val split used during training
    hazy_dir  = os.path.join(args.data_root, args.hazy_dir)
    gt_dir    = os.path.join(args.data_root, args.gt_dir)
    all_pairs = find_pairs(hazy_dir, gt_dir)
    _, val_pairs = train_val_split(all_pairs, val_frac=args.val_frac, seed=42)
    print(f"  Validation pairs : {len(val_pairs)}")

    # Load model
    model = GammaUNet(base_ch=args.base_ch,
                      gamma_min=args.gamma_min,
                      gamma_max=args.gamma_max).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    print(f"  Checkpoint       : {args.checkpoint}  (epoch {ckpt.get('epoch','?')})")
    print(f"  Gamma sweep      : {gamma_values[0]} .. {gamma_values[-1]}"
          f"  (step={args.gamma_step}, {len(gamma_values)} values)\n")

    # Evaluate all validation images
    rows = []
    for hazy_path, gt_path in val_pairs:
        r = eval_image(hazy_path, gt_path, model, device, gamma_values, dcp_kw)
        rows.append(r)
        print(f"  {r['name']:30s}"
              f"  DCP: {r['psnr_dcp']:.2f}/{r['ssim_dcp']:.4f}"
              f"  Uni: {r['psnr_uni']:.2f}/{r['ssim_uni']:.4f}  (γ={r['best_gamma']:.1f})"
              f"  Net: {r['psnr_net']:.2f}/{r['ssim_net']:.4f}")

    # Print tables
    print_per_image_table(rows)
    avgs = print_summary_table(rows)

    # Save outputs
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    save_csv(rows, os.path.join(args.output_dir, 'per_image_results.csv'))


if __name__ == '__main__':
    main()