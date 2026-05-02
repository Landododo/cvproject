"""
Evaluation module.

Provides:
  1. evaluate_baseline() – DCP + best uniform gamma sweep on val/test set
  2. evaluate_model()    – spatial gamma U-Net on val/test set
  3. save_visual_comparison() – side-by-side PNG of hazy / DCP / model / GT
  4. print_results_table() – formatted comparison table
"""

import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dark_channel import dehaze, apply_gamma
from losses       import psnr as psnr_fn, ssim as ssim_fn
from model        import GammaUNet


# ---------------------------------------------------------------------------
# Metric helpers (numpy)
# ---------------------------------------------------------------------------

def _psnr_np(pred: np.ndarray, gt: np.ndarray) -> float:
    """PSNR on float32 arrays in [0, 1]."""
    mse = np.mean((pred - gt) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))


def _ssim_np(pred: np.ndarray, gt: np.ndarray, window: int = 11) -> float:
    """
    Channel-averaged SSIM on (H, W, 3) float32 images in [0, 1].
    Uses the PyTorch SSIM function via a quick conversion.
    """
    p = torch.from_numpy(pred.transpose(2, 0, 1)).unsqueeze(0)
    g = torch.from_numpy(gt  .transpose(2, 0, 1)).unsqueeze(0)
    return float(ssim_fn(p, g, window_size=window))


def _load_rgb(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0


def _save_rgb(arr: np.ndarray, path: str):
    Image.fromarray((arr.clip(0, 1) * 255).astype(np.uint8)).save(path)


# ---------------------------------------------------------------------------
# Baseline: DCP + uniform gamma sweep
# ---------------------------------------------------------------------------

def evaluate_baseline(
    pairs:        list[tuple[str, str]],
    gamma_values: list[float] = None,
    dcp_kwargs:   dict        = None,
    output_dir:   str         = None,
) -> dict:
    """
    Evaluate the DCP + uniform gamma baseline.

    For each image pair, dehazes with DCP then sweeps over gamma values to
    find the one that maximises PSNR.  Reports per-image and average metrics.

    Args:
        pairs:        list of (hazy_path, gt_path).
        gamma_values: gammas to try; defaults to 15 values in [0.5, 2.0].
        dcp_kwargs:   forwarded to dark_channel.dehaze().
        output_dir:   if given, saves dehazed images here.

    Returns:
        dict with keys 'per_image', 'avg_psnr', 'avg_ssim', 'best_gammas'.
    """
    if gamma_values is None:
        gamma_values = [round(0.5 + 0.1 * i, 1) for i in range(16)]   # 0.5..2.0

    dcp_kw   = dcp_kwargs or {}
    results  = []

    print("\n── Baseline: DCP + uniform gamma ──────────────────────────────")
    print(f"   Gamma sweep: {gamma_values}")
    print(f"   Pairs      : {len(pairs)}")

    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    for hazy_path, gt_path in pairs:
        name = Path(hazy_path).stem

        hazy = _load_rgb(hazy_path)
        gt   = _load_rgb(gt_path)

        t0    = time.perf_counter()
        dcp, _, _ = dehaze(hazy, **dcp_kw)
        dcp_time  = time.perf_counter() - t0

        # Sweep gamma values
        best_psnr  = -1.0
        best_ssim  = 0.0
        best_gamma = 1.0
        best_img   = dcp

        for g in gamma_values:
            img = apply_gamma(dcp, g)
            p   = _psnr_np(img, gt)
            if p > best_psnr:
                best_psnr  = p
                best_ssim  = _ssim_np(img, gt)
                best_gamma = g
                best_img   = img

        results.append({
            'name':       name,
            'psnr':       best_psnr,
            'ssim':       best_ssim,
            'best_gamma': best_gamma,
            'dcp_time_s': dcp_time,
        })
        print(f"   {name:20s}  PSNR={best_psnr:.2f} dB  SSIM={best_ssim:.4f}  γ={best_gamma:.1f}")

        if output_dir:
            _save_rgb(best_img, str(Path(output_dir) / f'{name}_baseline.png'))

    avg_psnr  = np.mean([r['psnr'] for r in results])
    avg_ssim  = np.mean([r['ssim'] for r in results])
    avg_gamma = np.mean([r['best_gamma'] for r in results])

    print(f"\n   AVERAGE  PSNR={avg_psnr:.2f} dB  SSIM={avg_ssim:.4f}  avg_γ={avg_gamma:.2f}")
    print("──────────────────────────────────────────────────────────────\n")

    return {
        'per_image':   results,
        'avg_psnr':    avg_psnr,
        'avg_ssim':    avg_ssim,
        'best_gammas': [r['best_gamma'] for r in results],
    }


# ---------------------------------------------------------------------------
# U-Net evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_model(
    model:       GammaUNet,
    pairs:       list[tuple[str, str]],
    device:      torch.device,
    dcp_kwargs:  dict = None,
    output_dir:  str  = None,
) -> dict:
    """
    Evaluate GammaUNet on a list of (hazy, gt) pairs at full resolution.

    Args:
        model:      trained GammaUNet (in eval mode).
        pairs:      list of (hazy_path, gt_path).
        device:     torch.device.
        dcp_kwargs: forwarded to dark_channel.dehaze().
        output_dir: if given, saves dehazed images and gamma-map PNGs here.

    Returns:
        dict with keys 'per_image', 'avg_psnr', 'avg_ssim',
                        'avg_inference_ms'.
    """
    model.eval()
    dcp_kw  = dcp_kwargs or {}
    results = []

    print("\n── U-Net (spatial gamma) evaluation ───────────────────────────")
    print(f"   Pairs  : {len(pairs)}")
    print(f"   Device : {device}")

    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    for hazy_path, gt_path in pairs:
        name = Path(hazy_path).stem

        hazy = _load_rgb(hazy_path)
        gt   = _load_rgb(gt_path)

        # DCP dehazing (CPU, numpy)
        t_dcp = time.perf_counter()
        dcp, _, _ = dehaze(hazy, **dcp_kw)
        dcp_ms = (time.perf_counter() - t_dcp) * 1000

        # Prepare tensors
        hazy_t = torch.from_numpy(hazy.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
        dcp_t  = torch.from_numpy(dcp .transpose(2, 0, 1)).unsqueeze(0).float().to(device)

        # # Inference
        # t_inf = time.perf_counter()
        # gamma_map = model(hazy_t)
        # pred_t    = GammaUNet.apply_gamma(dcp_t, gamma_map)
        # Inference
        t_inf = time.perf_counter()
        gamma_map = model(hazy_t, dcp_t)                     # <-- Added dcp_t here
        pred_t    = GammaUNet.apply_gamma(dcp_t, gamma_map)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        inf_ms = (time.perf_counter() - t_inf) * 1000

        # Back to numpy
        pred_np = pred_t.squeeze(0).cpu().numpy().transpose(1, 2, 0).clip(0, 1)
        gmap_np = gamma_map.squeeze().cpu().numpy()   # (H, W)

        p = _psnr_np(pred_np, gt)
        s = _ssim_np(pred_np, gt)

        results.append({
            'name':          name,
            'psnr':          p,
            'ssim':          s,
            'dcp_ms':        dcp_ms,
            'inference_ms':  inf_ms,
            'total_ms':      dcp_ms + inf_ms,
        })
        print(
            f"   {name:20s}  PSNR={p:.2f} dB  SSIM={s:.4f}"
            f"  DCP={dcp_ms:.0f}ms  Net={inf_ms:.0f}ms"
        )

        if output_dir:
            _save_rgb(pred_np, str(Path(output_dir) / f'{name}_unet.png'))
            # Save gamma map as a viridis-coloured PNG
            _save_gamma_map(gmap_np, str(Path(output_dir) / f'{name}_gamma.png'))

    avg_psnr = np.mean([r['psnr'] for r in results])
    avg_ssim = np.mean([r['ssim'] for r in results])
    avg_inf  = np.mean([r['total_ms'] for r in results])

    print(f"\n   AVERAGE  PSNR={avg_psnr:.2f} dB  SSIM={avg_ssim:.4f}  latency={avg_inf:.0f}ms")
    print("──────────────────────────────────────────────────────────────\n")

    return {
        'per_image':        results,
        'avg_psnr':         avg_psnr,
        'avg_ssim':         avg_ssim,
        'avg_inference_ms': avg_inf,
    }


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def _save_gamma_map(gmap: np.ndarray, path: str):
    """Save a gamma map as a false-colour PNG (viridis-like)."""
    gmin, gmax = gmap.min(), gmap.max()
    norm = (gmap - gmin) / (gmax - gmin + 1e-8)
    # Simple blue-green-yellow colormap (no matplotlib needed)
    r = (norm * 255).astype(np.uint8)
    g = ((1 - np.abs(norm - 0.5) * 2) * 255).astype(np.uint8)
    b = ((1 - norm) * 255).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=2)
    Image.fromarray(rgb).save(path)


def save_visual_comparison(
    hazy_path:  str,
    gt_path:    str,
    model:      GammaUNet,
    device:     torch.device,
    save_path:  str,
    dcp_kwargs: dict = None,
):
    """
    Save a 4-panel comparison:  Hazy | DCP | U-Net | Ground Truth

    Args:
        hazy_path: path to hazy input image.
        gt_path:   path to GT clear image.
        model:     trained GammaUNet (eval mode).
        device:    torch.device.
        save_path: output PNG path.
        dcp_kwargs: forwarded to dark_channel.dehaze().
    """
    dcp_kw = dcp_kwargs or {}
    model.eval()

    hazy = _load_rgb(hazy_path)
    gt   = _load_rgb(gt_path)

    dcp, _, _ = dehaze(hazy, **dcp_kw)

    hazy_t = torch.from_numpy(hazy.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
    dcp_t  = torch.from_numpy(dcp .transpose(2, 0, 1)).unsqueeze(0).float().to(device)

    # with torch.no_grad():
    #     gmap = model(hazy_t)
    #     pred = GammaUNet.apply_gamma(dcp_t, gmap)
    with torch.no_grad():
        gmap = model(hazy_t, dcp_t)                          # <-- Added dcp_t here
        pred = GammaUNet.apply_gamma(dcp_t, gmap)

    pred_np = pred.squeeze(0).cpu().numpy().transpose(1, 2, 0).clip(0, 1)

    # Build side-by-side
    # panels = [hazy, dcp, pred_np, gt]
    # labels = ['Hazy Input', 'DCP Baseline', 'Spatial Gamma (Ours)', 'Ground Truth']

    # H, W = hazy.shape[:2]
    # canvas = np.ones((H + 30, W * 4, 3), dtype=np.uint8) * 255

    # for i, (panel, label) in enumerate(zip(panels, labels)):
    #     canvas[30:, i*W:(i+1)*W] = (panel.clip(0, 1) * 255).astype(np.uint8)
    #     # Simple text header (white background, no matplotlib dependency)
    #     # Just leave the white bar – text rendering requires PIL Draw
    # img = Image.fromarray(canvas)

    # # Add labels using PIL
    # try:
    #     from PIL import ImageDraw
    #     draw = ImageDraw.Draw(img)
    #     for i, label in enumerate(labels):
    #         draw.text((i * W + 5, 5), label, fill=(0, 0, 0))
    # except Exception:
    #     pass

    # img.save(save_path)
    # print(f"  ✓ Visual comparison saved → {save_path}")
    # Build side-by-side
    # Build side-by-side
    panels = [hazy, dcp, pred_np, gt]
    labels = ['Hazy Input', 'Uniform Gamma', 'Spatial Gamma (Ours)', 'Ground Truth']

    H, W = hazy.shape[:2]
    header_h = 60  # Increased height to 60px
    canvas = np.ones((H + header_h, W * 4, 3), dtype=np.uint8) * 255

    for i, (panel, label) in enumerate(zip(panels, labels)):
        canvas[header_h:, i*W:(i+1)*W] = (panel.clip(0, 1) * 255).astype(np.uint8)
    img = Image.fromarray(canvas)

    # Add labels using PIL
    try:
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(img)
        
        # 1. Force a larger font
        try:
            # Pillow 10+ supports this
            font = ImageFont.load_default(size=40)
        except Exception:
            try:
                # Windows / Mac common font
                font = ImageFont.truetype("arial.ttf", 40)
            except IOError:
                try:
                    # Linux common font
                    font = ImageFont.truetype("DejaVuSans.ttf", 40)
                except IOError:
                    # Absolute fallback
                    font = ImageFont.load_default()

        # 2. Center the text perfectly
        for i, label in enumerate(labels):
            # Get text dimensions (handles both new and older Pillow versions)
            try:
                bbox = draw.textbbox((0, 0), label, font=font)
                text_w = bbox[2] - bbox[0]
                text_h = bbox[3] - bbox[1]
            except AttributeError:
                text_w, text_h = draw.textsize(label, font=font)
            
            # Calculate exact center coordinates
            x = i * W + (W - text_w) // 2
            y = (header_h - text_h) // 2 - 5 # -5 just nudges it up slightly to look visually balanced
            
            draw.text((x, y), label, fill=(0, 0, 0), font=font)
            
    except Exception as e:
        print(f"  Warning: Text drawing failed -> {e}")

    img.save(save_path)


# ---------------------------------------------------------------------------
# Results table
# ---------------------------------------------------------------------------

def print_results_table(baseline: dict, unet: dict):
    """Print a formatted comparison table."""
    print("\n" + "=" * 65)
    print(f"  {'Method':<30} {'PSNR (dB)':>10} {'SSIM':>10}")
    print("-" * 65)
    print(f"  {'DCP + Uniform Gamma (baseline)':<30} {baseline['avg_psnr']:>10.2f} {baseline['avg_ssim']:>10.4f}")
    print(f"  {'DCP + Spatial Gamma U-Net (ours)':<30} {unet['avg_psnr']:>10.2f} {unet['avg_ssim']:>10.4f}")
    delta_psnr = unet['avg_psnr'] - baseline['avg_psnr']
    delta_ssim = unet['avg_ssim'] - baseline['avg_ssim']
    print("-" * 65)
    sign_p = '+' if delta_psnr >= 0 else ''
    sign_s = '+' if delta_ssim >= 0 else ''
    print(f"  {'Δ (ours − baseline)':<30} {sign_p+f'{delta_psnr:.2f}':>10} {sign_s+f'{delta_ssim:.4f}':>10}")
    print("=" * 65 + "\n")

if __name__ == '__main__':
    import argparse
    import json
    
    # Try to import find_pairs, or fallback to a simple matching mechanism
    try:
        from dataset import find_pairs
    except ImportError:
        def find_pairs(hazy_dir, gt_dir):
            import os
            h_files = sorted([f for f in os.listdir(hazy_dir) if f.endswith('.png')])
            return [(os.path.join(hazy_dir, f), os.path.join(gt_dir, f.replace('_hazy', '_GT'))) 
                    for f in h_files]

    parser = argparse.ArgumentParser(description="Standalone Model Evaluation")
    parser.add_argument('--hazy_dir', required=True, help="Directory containing hazy images")
    parser.add_argument('--gt_dir', required=True, help="Directory containing GT images")
    parser.add_argument('--checkpoint', required=True, help="Path to best_model.pth")
    parser.add_argument('--output_dir', default='eval_results', help="Where to save outputs")
    parser.add_argument('--device', default='auto', help="'auto', 'cuda', or 'cpu'")
    args = parser.parse_args()

    # 1. Setup Device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"\nInitializing Evaluation on {device}...")

    # 2. Find Images
    pairs = find_pairs(args.hazy_dir, args.gt_dir)
    # Filter out missing pairs
    pairs = [(h, g) for h, g in pairs if os.path.exists(g)]
    print(f"Found {len(pairs)} complete image pairs.")

    if len(pairs) == 0:
        print("No image pairs found. Please check your directories.")
        exit(1)
    
    num_samples = 35
    if  num_samples < len(pairs):
        import random
        pairs = random.sample(pairs, num_samples)
        print(f"Randomly selected {num_samples} pairs for quick testing.")
    # 3. Load Model
    model = GammaUNet().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    print(f"Loaded checkpoint from {args.checkpoint}")

    # 4. Run Evaluation (Generates Unet Outputs and Gamma Maps)
    unet_out_dir = os.path.join(args.output_dir, 'unet_outputs')
    results = evaluate_model(model, pairs, device, output_dir=unet_out_dir)
    
    # Save metrics JSON
    with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)

    # 5. Generate Side-by-Side Visual Comparisons
    print("\nGenerating side-by-side visual comparisons...")
    comp_dir = Path(args.output_dir) / 'comparisons'
    comp_dir.mkdir(exist_ok=True, parents=True)
    
    for hazy_path, gt_path in pairs:
        name = Path(hazy_path).stem.replace('_hazy', '')
        save_path = str(comp_dir / f'{name}_comparison.png')
        save_visual_comparison(hazy_path, gt_path, model, device, save_path)
    
    print(f"\nDone! All evaluation outputs saved to: {args.output_dir}")