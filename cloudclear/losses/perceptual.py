"""Perceptual loss for 3-band (Green, Red, NIR) satellite imagery.

Uses LPIPS when available. Because our bands are G/R/NIR rather than natural
RGB, we remap [G, R, NIR] -> [NIR, R, G] (NIR as a pseudo-blue) so the channel
statistics better match what LPIPS / VGG expect.

Fallbacks (in order):
  1. LPIPS (lpips package)
  2. torchvision VGG16 feature-space L1 (ImageNet-pretrained if downloadable,
     else random-but-fixed features — still a valid multi-scale feature metric)
  3. Multi-scale L1 in pixel space (always works, no external weights)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import get_logger, have

log = get_logger("cloudclear.losses.perceptual")


def _remap_bands(x: torch.Tensor) -> torch.Tensor:
    """[B, 3, H, W] with channels (G, R, NIR) -> (NIR, R, G)."""
    if x.shape[1] != 3:
        return x
    g, r, nir = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return torch.cat([nir, r, g], dim=1)


class PerceptualLoss(nn.Module):
    def __init__(self, net: str = "vgg"):
        super().__init__()
        self.backend = "pixel"
        self.lpips_fn = None
        self.vgg = None

        if have("lpips"):
            try:
                import lpips

                self.lpips_fn = lpips.LPIPS(net=net, verbose=False)
                for p in self.lpips_fn.parameters():
                    p.requires_grad = False
                self.backend = "lpips"
                log.info("PerceptualLoss backend: LPIPS(%s)", net)
            except Exception as e:  # noqa: BLE001
                log.warning("LPIPS init failed (%s); falling back.", e)

        if self.backend == "pixel" and have("torchvision"):
            try:
                self.vgg = _build_vgg_features()
                self.backend = "vgg"
                log.info("PerceptualLoss backend: torchvision VGG16 features")
            except Exception as e:  # noqa: BLE001
                log.warning("VGG init failed (%s); using multiscale-L1.", e)

        if self.backend == "pixel":
            log.info("PerceptualLoss backend: multiscale-L1 (no external weights)")

    def _normalize_imagenet(self, x):
        # NOTE: must NOT be wrapped in no_grad — gradients have to flow back
        # through this affine normalisation to the generator.
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_r = _remap_bands(pred)
        tgt_r = _remap_bands(target)

        if self.backend == "lpips":
            # LPIPS expects inputs in [-1, 1]
            p = pred_r * 2 - 1
            t = tgt_r * 2 - 1
            return self.lpips_fn(p, t).mean()

        if self.backend == "vgg":
            p = self._normalize_imagenet(pred_r)
            t = self._normalize_imagenet(tgt_r)
            loss = 0.0
            fp = p
            ft = t
            for layer in self.vgg:
                fp = layer(fp)
                ft = layer(ft)
                if isinstance(layer, nn.ReLU):
                    loss = loss + F.l1_loss(fp, ft)
            return loss

        # multiscale-L1 fallback
        loss = F.l1_loss(pred_r, tgt_r)
        cur_p, cur_t = pred_r, tgt_r
        for _ in range(3):
            cur_p = F.avg_pool2d(cur_p, 2)
            cur_t = F.avg_pool2d(cur_t, 2)
            loss = loss + F.l1_loss(cur_p, cur_t)
        return loss / 4.0


def _build_vgg_features():
    """Return a frozen list of early VGG16 layers (up to relu3_3)."""
    import torchvision

    try:
        weights = torchvision.models.VGG16_Weights.IMAGENET1K_V1
        vgg = torchvision.models.vgg16(weights=weights).features
    except Exception:  # noqa: BLE001 - offline: use random init weights
        vgg = torchvision.models.vgg16(weights=None).features
    layers = nn.ModuleList()
    for i, layer in enumerate(vgg):
        layers.append(layer)
        if i >= 15:  # up to relu3_3
            break
    for p in layers.parameters():
        p.requires_grad = False
    layers.eval()
    return layers
