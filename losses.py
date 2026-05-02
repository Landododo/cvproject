# implements loss functions

import torch
import torch.nn as nn
import torch.nn.functional as F


# SSIM implementation

def _gaussian_kernel(window_size: int, sigma: float, channels: int) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g1d    = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g1d    = g1d / g1d.sum()
    kernel = g1d.outer(g1d).view(1, 1, window_size, window_size)
    return kernel.expand(channels, 1, window_size, window_size)


def ssim(pred, target, window_size=11, sigma=1.5,
         C1=(0.01**2), C2=(0.03**2)):
    B, C, H, W = pred.shape
    kernel = _gaussian_kernel(window_size, sigma, C).to(pred.device)

    def gauss(x):
        return F.conv2d(x, kernel, padding=window_size // 2, groups=C)

    mu_p, mu_t   = gauss(pred), gauss(target)
    mu_p2, mu_t2 = mu_p * mu_p, mu_t * mu_t
    mu_pt        = mu_p * mu_t

    sig_p2 = gauss(pred   * pred)   - mu_p2
    sig_t2 = gauss(target * target) - mu_t2
    sig_pt = gauss(pred   * target) - mu_pt

    num = (2 * mu_pt + C1) * (2 * sig_pt + C2)
    den = (mu_p2 + mu_t2 + C1) * (sig_p2 + sig_t2 + C2)
    return (num / (den + 1e-8)).mean()


# PSNR implimentation (justfrom the forumla in paper)

def psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = F.mse_loss(pred, target)
    return 10.0 * torch.log10(1.0 / (mse + 1e-10))


# Perceptual loss (VGG16 relu2_2 + relu3_3)

class VGGPerceptual(nn.Module):
    """
    Perceptual loss using frozen VGG16 feature layers.

    Extracts features at relu2_2 (fine texture) and relu3_3 (mid-level
    structure), which are the most useful layers for image restoration.

    Images are expected in [0, 1]; internally normalised to ImageNet stats.
    """

    def __init__(self):
        super().__init__()
        try:
            from torchvision import models
            vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
            # relu2_2 = layers 0-9, relu3_3 = layers 0-16
            self.slice1 = nn.Sequential(*list(vgg.features)[:10]).eval()
            self.slice2 = nn.Sequential(*list(vgg.features)[10:17]).eval()
            for p in self.parameters():
                p.requires_grad = False
            self.available = True
            print("  [loss] VGG perceptual loss: enabled (relu2_2 + relu3_3)")
        except Exception as e:
            self.available = False
            print(f"  [loss] VGG perceptual loss: disabled ({e})")

        # ImageNet normalisation
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.register_buffer('std',  torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self.available:
            return torch.tensor(0.0, device=pred.device)

        p = (pred   - self.mean) / self.std
        t = (target - self.mean) / self.std

        p1, t1 = self.slice1(p), self.slice1(t)
        p2, t2 = self.slice2(p1), self.slice2(t1)

        return F.l1_loss(p1, t1) + F.l1_loss(p2, t2)


# Combined loss

class DehazeLoss(nn.Module):
    """
    L = alpha * L1  +  beta * (1 - SSIM)  +  gamma_p * Perceptual

    Default weights:
        alpha   = 0.6   (L1 — pixel fidelity)
        beta    = 0.2   (1-SSIM — structural similarity)
        gamma_p = 0.2   (perceptual — texture sharpness)

    The perceptual weight is what breaks the plateau seen in pure L1+SSIM
    training — it penalises blurry outputs even when pixel error is low.
    """

    def __init__(self,
                 alpha:    float = 0.60,
                 beta:     float = 0.20,
                 gamma_p:  float = 0.20,
                 ssim_window: int = 11,
                 use_perceptual: bool = True):
        super().__init__()
        self.alpha   = alpha
        self.beta    = beta
        self.gamma_p = gamma_p if use_perceptual else 0.0
        self.ssim_window = ssim_window

        if use_perceptual and gamma_p > 0:
            self.perceptual = VGGPerceptual()
        else:
            self.perceptual = None

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        l1_loss   = F.l1_loss(pred, target)
        ssim_loss = 1.0 - ssim(pred, target, window_size=self.ssim_window)

        loss = self.alpha * l1_loss + self.beta * ssim_loss

        if self.perceptual is not None and self.gamma_p > 0:
            perc_loss = self.perceptual(pred, target)
            loss = loss + self.gamma_p * perc_loss

        return loss