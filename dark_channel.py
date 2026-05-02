#Dark Channel Prior dehazing implementation


import numpy as np
from scipy.ndimage import minimum_filter, uniform_filter


def dark_channel(img: np.ndarray, patch_size: int = 15) -> np.ndarray:
    """
    Compute the dark channel of an image.

    Args:
        img: array of shape (H, W, 3), values in [0, 1].
        patch_size: size of the local patch (square).

    Returns:
        dark: float32 array of shape (H, W).
    """
    min_c = np.min(img, axis=2)                       # min across RGB
    dark  = minimum_filter(min_c, size=patch_size)    # min over local patch
    return dark


def estimate_atmospheric_light(img: np.ndarray,
                                dc: np.ndarray,
                                top_frac: float = 0.001) -> np.ndarray:
    """
    Estimate global atmospheric light A from the brightest haze-opaque pixels.

    takes in 3 channel img and 1 channel dark channel, returns 3 channel atmospheric light
    """
    H, W   = dc.shape
    n_pick = max(int(H * W * top_frac), 1)

    flat_dc  = dc.ravel()
    flat_img = img.reshape(-1, 3)

    # Indices of the top-n brightest dark-channel pixels
    top_idx = np.argpartition(flat_dc, -n_pick)[-n_pick:]
    A = flat_img[top_idx].max(axis=0)   # brightest per channel
    return A.astype(np.float32)


def estimate_transmission(img: np.ndarray,
                           A: np.ndarray,
                           omega: float = 0.95,
                           patch_size: int = 15) -> np.ndarray:
    """
    Estimate the raw (un-refined) transmission map.

    does:
    t(x) = 1 - omega * dark_channel(I / A)

    takes in 3 channel img and 3 channel atmospheric light, returns 1 channel transmission map
    """
    normalized = img / (A[np.newaxis, np.newaxis, :] + 1e-8)
    dc = dark_channel(normalized, patch_size)
    t  = 1.0 - omega * dc
    return t.astype(np.float32)


def guided_filter(guide: np.ndarray,
                  src: np.ndarray,
                  radius: int = 40,
                  eps: float = 1e-3) -> np.ndarray:
    """
    Edge-preserving guided filter made by kaiming.
    """
    def box(x, r):
        return uniform_filter(x, size=2 * r + 1)

    mean_I  = box(guide, radius)
    mean_p  = box(src,   radius)
    mean_Ip = box(guide * src,   radius)
    mean_II = box(guide * guide, radius)

    cov_Ip = mean_Ip - mean_I * mean_p
    var_I  = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = box(a, radius)
    mean_b = box(b, radius)

    return (mean_a * guide + mean_b).astype(np.float32)


# ---------------------------------------------------------------------------
# Full dehazing pipeline
# ---------------------------------------------------------------------------

def dehaze(img: np.ndarray,
           patch_size: int     = 15,
           omega: float        = 0.95,
           t_min: float        = 0.1,
           guided_radius: int  = 40,
           guided_eps: float   = 1e-3
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Single-image dehazing via the Dark Channel Prior.

   takes in a 3 channel hazy image, returns the dehazed image, the refined transmission map, and the atmospheric light estimate.
    """
    img = img.astype(np.float32)
    img = np.clip(img, 0.0, 1.0)

    # Step 1 – dark channel + atmospheric light
    dc = dark_channel(img, patch_size)
    A  = estimate_atmospheric_light(img, dc)

    # Step 2 – raw transmission
    t_raw = estimate_transmission(img, A, omega, patch_size)

    # Step 3 – guided-filter refinement (grayscale guide)
    guide    = np.mean(img, axis=2)
    t_refine = guided_filter(guide, t_raw, radius=guided_radius, eps=guided_eps)
    t_refine = np.clip(t_refine, t_min, 1.0)

    # Step 4 – scene radiance recovery: J = (I - A) / t + A
    J = (img - A[np.newaxis, np.newaxis, :]) / t_refine[:, :, np.newaxis] + A[np.newaxis, np.newaxis, :]
    J = np.clip(J, 0.0, 1.0)

    return J, t_refine, A


def apply_gamma(img: np.ndarray, gamma: float) -> np.ndarray:
    """
    Uniform gamma correction:  out = img ^ gamma

    gamma > 1  →  darkens
    gamma < 1  →  brightens
    """
    return np.clip(img ** gamma, 0.0, 1.0)