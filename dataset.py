# Dataset loading for NH-HAZE paried images

import os
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from dark_channel import dehaze

# helper fns:
def _img_id(filename: str) -> str:
    """Extract numeric ID: '01_hazy.png' -> '01'."""
    return Path(filename).stem.split('_')[0]


def find_pairs(hazy_dir: str, gt_dir: str) -> list:
    """Match hazy and GT images by numeric prefix. Returns sorted list of (hazy, gt) paths."""
    hazy_files = sorted(
        [f for f in os.listdir(hazy_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))],
        key=_img_id
    )
    gt_files = sorted(
        [f for f in os.listdir(gt_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))],
        key=_img_id
    )
    gt_map = {_img_id(f): os.path.join(gt_dir, f) for f in gt_files}

    pairs = []
    for hf in hazy_files:
        hid = _img_id(hf)
        if hid in gt_map:
            pairs.append((os.path.join(hazy_dir, hf), gt_map[hid]))
        else:
            print(f"[dataset] Warning: no GT match for {hf} (id={hid})")
    return pairs


def _to_tensor(arr: np.ndarray) -> torch.Tensor:
    """(H, W, 3) float32 -> (3, H, W) float32 tensor."""
    return torch.from_numpy(arr.transpose(2, 0, 1)).float()


def _load_rgb(path: str) -> np.ndarray:
    """Load image as float32 (H, W, 3) in [0, 1]."""
    return np.array(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0


def _rotate90(arr: np.ndarray, k: int) -> np.ndarray:
    """Rotate image by k*90 degrees (k in 0,1,2,3)."""
    return np.ascontiguousarray(np.rot90(arr, k=k, axes=(0, 1)))


def _color_jitter(img: np.ndarray, strength: float = 0.10) -> np.ndarray:
    """
    Apply mild HSV colour jitter to an RGB image.

    Shifts hue by +-strength, scales saturation and value independently
    by a random factor in [1-strength, 1+strength].
    Applied identically to hazy, DCP, and GT within a sample.
    """
    from PIL import Image as PILImage
    pil = PILImage.fromarray((img.clip(0, 1) * 255).astype(np.uint8)).convert('HSV')
    hsv = np.array(pil, dtype=np.float32)

    # Hue shift (circular, uint8 0-255 wraps naturally)
    h_shift = random.uniform(-strength, strength) * 255
    hsv[:, :, 0] = (hsv[:, :, 0] + h_shift) % 256

    # Saturation scale
    s_scale = random.uniform(1 - strength, 1 + strength)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * s_scale, 0, 255)

    # Value scale
    v_scale = random.uniform(1 - strength, 1 + strength)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * v_scale, 0, 255)

    out_pil = PILImage.fromarray(hsv.astype(np.uint8), mode='HSV').convert('RGB')
    return np.array(out_pil, dtype=np.float32) / 255.0


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class HazeDataset(Dataset):
    """
    Paired hazy / ground-truth dataset with on-the-fly DCP dehazing.

    Each sample returns:
        hazy_t : (3, H, W)  original hazy patch
        dcp_t  : (3, H, W)  DCP-dehazed patch
        gt_t   : (3, H, W)  ground-truth clear patch
    """

    def __init__(
        self,
        pairs:        list,
        patch_size:   int   = 512,     # increased from 256
        augment:      bool  = True,
        full_res:     bool  = False,
        multiscale:   bool  = True,    # random scale before crop
        color_jitter: bool  = True,    # HSV jitter
        dcp_kwargs:   dict  = None,
    ):
        self.pairs        = pairs
        self.patch_size   = patch_size
        self.augment      = augment
        self.full_res     = full_res
        self.multiscale   = multiscale
        self.color_jitter = color_jitter
        self.dcp_kw       = dcp_kwargs or {}

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        hazy_path, gt_path = self.pairs[idx]

        hazy = _load_rgb(hazy_path)
        gt   = _load_rgb(gt_path)

        # ── Multi-scale resize (training only) ───────────────────────────────
        if not self.full_res and self.multiscale and self.augment:
            scale = random.uniform(0.75, 1.25)
            H0, W0 = hazy.shape[:2]
            nH, nW = max(int(H0 * scale), self.patch_size), max(int(W0 * scale), self.patch_size)
            hazy_pil = Image.fromarray((hazy * 255).astype(np.uint8))
            gt_pil   = Image.fromarray((gt   * 255).astype(np.uint8))
            hazy = np.array(hazy_pil.resize((nW, nH), Image.BICUBIC)) / 255.0
            gt   = np.array(gt_pil.resize(  (nW, nH), Image.BICUBIC)) / 255.0

        # ── Random crop (training only) ──────────────────────────────────────
        if not self.full_res:
            H, W = hazy.shape[:2]
            ps   = self.patch_size
            if H < ps or W < ps:
                scale = max(ps / H, ps / W) + 0.05
                nH, nW = int(H * scale), int(W * scale)
                hazy_pil = Image.fromarray((hazy * 255).astype(np.uint8))
                gt_pil   = Image.fromarray((gt   * 255).astype(np.uint8))
                hazy = np.array(hazy_pil.resize((nW, nH), Image.BICUBIC)) / 255.0
                gt   = np.array(gt_pil.resize(  (nW, nH), Image.BICUBIC)) / 255.0
                H, W = nH, nW

            i = random.randint(0, H - ps)
            j = random.randint(0, W - ps)
            hazy = hazy[i:i+ps, j:j+ps]
            gt   = gt  [i:i+ps, j:j+ps]

        # ── DCP dehazing ─────────────────────────────────────────────────────
        dcp, _, _ = dehaze(hazy, **self.dcp_kw)

        # ── Augmentation ─────────────────────────────────────────────────────
        if self.augment:
            # Horizontal flip
            if random.random() > 0.5:
                hazy = np.ascontiguousarray(np.flip(hazy, axis=1))
                gt   = np.ascontiguousarray(np.flip(gt,   axis=1))
                dcp  = np.ascontiguousarray(np.flip(dcp,  axis=1))

            # Vertical flip  (new)
            if random.random() > 0.5:
                hazy = np.ascontiguousarray(np.flip(hazy, axis=0))
                gt   = np.ascontiguousarray(np.flip(gt,   axis=0))
                dcp  = np.ascontiguousarray(np.flip(dcp,  axis=0))

            # Random 90-degree rotation  (new)
            k = random.randint(0, 3)
            if k > 0:
                hazy = _rotate90(hazy, k)
                gt   = _rotate90(gt,   k)
                dcp  = _rotate90(dcp,  k)

            # Colour jitter  (new) — same shift applied to all three
            if self.color_jitter and random.random() > 0.5:
                # Compute a consistent jitter by fixing random state
                rstate = random.getstate()
                hazy = _color_jitter(hazy)
                random.setstate(rstate)
                gt   = _color_jitter(gt)
                random.setstate(rstate)
                dcp  = _color_jitter(dcp)

        return _to_tensor(hazy), _to_tensor(dcp), _to_tensor(gt)


# ---------------------------------------------------------------------------
# Split utility
# ---------------------------------------------------------------------------

def train_val_split(pairs: list, val_frac: float = 0.18, seed: int = 42):
    """
    Deterministic train / val split.
    With 55 NH-HAZE pairs: ~45 train / ~10 val.
    """
    rng = random.Random(seed)
    shuffled = pairs[:]
    rng.shuffle(shuffled)
    n_val = max(1, round(len(shuffled) * val_frac))
    return shuffled[n_val:], shuffled[:n_val]