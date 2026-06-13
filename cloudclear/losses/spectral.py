"""Spectral Angle Mapper (SAM) loss for spectral fidelity."""
from __future__ import annotations

import torch


def spectral_angle_mapper_loss(pred: torch.Tensor, target: torch.Tensor,
                               reduction: str = "mean", eps: float = 1e-7) -> torch.Tensor:
    """SAM loss: mean spectral angle (radians) between per-pixel spectral vectors.

    Args:
        pred, target: [B, C, H, W] tensors in [0, 1].
        reduction: 'mean' | 'sum' | 'none'.

    Returns:
        Scalar loss (or per-pixel map if reduction='none'). Lower is better;
        0 means perfectly aligned spectra.
    """
    # dot product across the channel/spectral dimension
    dot = torch.sum(pred * target, dim=1)                      # [B, H, W]
    norm_pred = torch.sqrt(torch.sum(pred ** 2, dim=1) + eps)  # [B, H, W]
    norm_tgt = torch.sqrt(torch.sum(target ** 2, dim=1) + eps)
    cos = dot / (norm_pred * norm_tgt + eps)
    cos = torch.clamp(cos, -1.0 + eps, 1.0 - eps)
    angle = torch.acos(cos)                                    # radians, [B, H, W]

    if reduction == "mean":
        return angle.mean()
    if reduction == "sum":
        return angle.sum()
    return angle
