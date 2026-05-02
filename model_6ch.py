"""
6 channel model definition for spatial gamma estimation. 
Takes in 3 channels of hazy input image and 3 changels of DCP-dehazed image, and outputs a pixel-wise gamma map.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ConvINReLU(nn.Module):
    """Conv2d → InstanceNorm → LeakyReLU."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3,
                 stride: int = 1, relu: bool = True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel, stride=stride,
                      padding=kernel // 2, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
        ]
        if relu:
            layers.append(nn.LeakyReLU(0.1, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class DoubleConv(nn.Module):
    """Two consecutive ConvINReLU blocks."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvINReLU(in_ch,  out_ch),
            ConvINReLU(out_ch, out_ch),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """Strided conv (x2) downsample + double conv."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvINReLU(in_ch, in_ch, stride=2),
            DoubleConv(in_ch, out_ch),
        )

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    """Bilinear upsample (x2), skip concatenation, double conv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x  = self.up(x)
        dH = skip.shape[2] - x.shape[2]
        dW = skip.shape[3] - x.shape[3]
        if dH > 0 or dW > 0:
            x = F.pad(x, [dW // 2, dW - dW // 2, dH // 2, dH - dH // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation channel attention block.

    Globally pools spatial dimensions, passes through a small bottleneck MLP,
    and re-scales each channel. Adds negligible parameters but consistently
    improves feature selection in image restoration tasks.

    Args:
        channels:  number of input/output channels.
        reduction: bottleneck reduction ratio (default 8).
    """

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.se(x).view(x.shape[0], x.shape[1], 1, 1)
        return x * w


# ---------------------------------------------------------------------------
# GammaUNet  (v2)
# ---------------------------------------------------------------------------

class GammaUNet(nn.Module):
    """
    U-Net that estimates a pixel-wise gamma map from hazy + DCP inputs.

    Args:
        base_ch:   base channel width (encoder uses [b, 2b, 4b, 8b]).
        gamma_min: minimum output gamma value.
        gamma_max: maximum output gamma value.
    """

    def __init__(
        self,
        base_ch:   int   = 32,
        gamma_min: float = 0.4,
        gamma_max: float = 2.5,
    ):
        super().__init__()
        b = base_ch
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max

        # Encoder — 6-channel input: hazy (3) + DCP (3)
        self.enc0 = DoubleConv(6,      b)
        self.enc1 = Down(b,     b * 2)
        self.enc2 = Down(b * 2, b * 4)
        self.enc3 = Down(b * 4, b * 8)   # bottleneck

        # SE attention at bottleneck
        self.se = SEBlock(b * 8, reduction=8)

        # Decoder
        self.dec2 = Up(b * 8, b * 4, b * 4)
        self.dec1 = Up(b * 4, b * 2, b * 2)
        self.dec0 = Up(b * 2, b,     b)

        # Prediction head
        self.head = nn.Sequential(
            nn.Conv2d(b, b // 2, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(b // 2, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(b // 2, 1, kernel_size=1, bias=True),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='leaky_relu', a=0.1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.InstanceNorm2d) and m.affine:
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, hazy: torch.Tensor, dcp: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hazy: (B, 3, H, W) hazy input image in [0, 1].
            dcp:  (B, 3, H, W) DCP-dehazed image in [0, 1].

        Returns:
            gamma_map: (B, 1, H, W) in [gamma_min, gamma_max].
        """
        x  = torch.cat([hazy, dcp], dim=1)   # (B, 6, H, W)

        e0 = self.enc0(x)
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        e3 = self.se(self.enc3(e2))

        d2 = self.dec2(e3, e2)
        d1 = self.dec1(d2, e1)
        d0 = self.dec0(d1, e0)

        raw   = self.head(d0)
        gamma = self.gamma_min + (self.gamma_max - self.gamma_min) * torch.sigmoid(raw)
        return gamma

    @staticmethod
    def apply_gamma(dcp: torch.Tensor, gamma_map: torch.Tensor) -> torch.Tensor:
        """
        Apply a per-pixel gamma map to a DCP-dehazed image.

        out[b, c, i, j] = dcp[b, c, i, j] ^ gamma_map[b, 0, i, j]

        Differentiable w.r.t. gamma_map for gamma > 0 and dcp > 0.
        """
        return torch.pow(dcp.clamp(min=1e-6), gamma_map).clamp(0.0, 1.0)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    model = GammaUNet()
    print(f"GammaUNet v2 parameters: {model.count_parameters():,}")

    hazy = torch.rand(2, 3, 256, 256)
    dcp  = torch.rand(2, 3, 256, 256)
    gmap = model(hazy, dcp)
    out  = GammaUNet.apply_gamma(dcp, gmap)

    print(f"Gamma map  -> shape={gmap.shape}, range=[{gmap.min():.3f}, {gmap.max():.3f}]")
    print(f"Output img -> shape={out.shape},  range=[{out.min():.3f}, {out.max():.3f}]")