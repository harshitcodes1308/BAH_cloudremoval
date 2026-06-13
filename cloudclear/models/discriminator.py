"""PatchGAN discriminators (single- and multi-scale) for adversarial training."""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class PatchGANDiscriminator(nn.Module):
    """A single-scale 70x70 PatchGAN discriminator.

    Architecture: Conv -> LeakyReLU, then n_layers of Conv-(IN)-LeakyReLU with
    increasing channels and stride 2, then a final 1-channel conv producing a
    spatial map of real/fake logits.
    """

    def __init__(self, in_channels: int = 3, n_layers: int = 4,
                 base_channels: int = 64, use_instance_norm: bool = True):
        super().__init__()
        norm = (lambda c: nn.InstanceNorm2d(c, affine=False)) if use_instance_norm \
            else (lambda c: nn.BatchNorm2d(c))

        layers: List[nn.Module] = [
            nn.Conv2d(in_channels, base_channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        nf = base_channels
        nf_prev = nf
        for i in range(1, n_layers):
            nf_prev = nf
            nf = min(base_channels * (2 ** i), base_channels * 8)
            stride = 2 if i < n_layers - 1 else 1
            layers += [
                nn.Conv2d(nf_prev, nf, kernel_size=4, stride=stride, padding=1, bias=False),
                norm(nf),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        layers += [nn.Conv2d(nf, 1, kernel_size=4, stride=1, padding=1)]
        self.model = nn.Sequential(*layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class MultiScalePatchGANDiscriminator(nn.Module):
    """Multi-scale PatchGAN: runs PatchGAN discriminators at 1x, 0.5x, 0.25x.

    Input:  [B, in_channels, H, W]
    Output: list of per-scale logit maps.
    """

    def __init__(self, in_channels: int = 3, n_layers: int = 4,
                 base_channels: int = 64, n_scales: int = 3):
        super().__init__()
        self.n_scales = n_scales
        self.discriminators = nn.ModuleList([
            PatchGANDiscriminator(in_channels, n_layers, base_channels)
            for _ in range(n_scales)
        ])
        self.downsample = nn.AvgPool2d(kernel_size=3, stride=2, padding=1,
                                       count_include_pad=False)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        # Each PatchGAN here halves the resolution ~4x internally, so inputs
        # below ~32px on a side can collapse to a zero-size feature map. We skip
        # scales whose input is too small, always keeping at least one output.
        min_size = 32
        outputs = []
        cur = x
        for i, disc in enumerate(self.discriminators):
            h, w = cur.shape[-2], cur.shape[-1]
            if outputs and min(h, w) < min_size:
                break
            outputs.append(disc(cur))
            if i < self.n_scales - 1:
                cur = self.downsample(cur)
        return outputs


def build_discriminator_from_config(cfg: dict) -> "MultiScalePatchGANDiscriminator":
    m = cfg.get("model", cfg)
    return MultiScalePatchGANDiscriminator(
        in_channels=int(m.get("out_channels", 3)),
        n_layers=4,
        base_channels=64,
        n_scales=3,
    )
