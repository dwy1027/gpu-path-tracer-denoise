from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DenoiseUNet(nn.Module):
    """Small U-Net that predicts a residual in log-radiance space.

    Input channels: noisy RGB (3) + albedo (3) + normal (3) + depth (1) = 10.
    """

    def __init__(self, in_channels: int = 10, base: int = 32):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)
        self.out = nn.Conv2d(base, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.up2(e3)
        if d2.shape[-2:] != e2.shape[-2:]:
            d2 = F.interpolate(d2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        residual = self.out(d1)
        noisy_log = x[:, 0:3]
        return noisy_log + residual


def pack_features(color: torch.Tensor, albedo: torch.Tensor, normal: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    depth = depth[:, 0:1]
    depth = depth / (depth.mean(dim=(2, 3), keepdim=True) + 1e-3)
    noisy_log = torch.log1p(torch.clamp(color, min=0.0))
    return torch.cat([noisy_log, albedo, normal, depth], dim=1)


def unpack_radiance(pred_log: torch.Tensor) -> torch.Tensor:
    return torch.expm1(pred_log).clamp_min(0.0)
