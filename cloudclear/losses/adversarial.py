"""Hinge adversarial losses for the multi-scale PatchGAN setup.

Both functions accept either a single tensor or a list of tensors (one per
discriminator scale) and average across scales.
"""
from __future__ import annotations

from typing import List, Union

import torch
import torch.nn.functional as F

TensorOrList = Union[torch.Tensor, List[torch.Tensor]]


def _as_list(x: TensorOrList) -> List[torch.Tensor]:
    return x if isinstance(x, (list, tuple)) else [x]


def hinge_generator_loss(disc_output: TensorOrList) -> torch.Tensor:
    """Generator hinge loss: encourages D(fake) to be large.  -E[D(fake)]."""
    outs = _as_list(disc_output)
    loss = 0.0
    for o in outs:
        loss = loss + (-o.mean())
    return loss / max(1, len(outs))


def hinge_discriminator_loss(disc_real: TensorOrList,
                             disc_fake: TensorOrList) -> torch.Tensor:
    """Discriminator hinge loss:
        E[relu(1 - D(real))] + E[relu(1 + D(fake))].
    """
    reals = _as_list(disc_real)
    fakes = _as_list(disc_fake)
    loss = 0.0
    n = max(len(reals), len(fakes))
    for i in range(n):
        r = reals[min(i, len(reals) - 1)]
        f = fakes[min(i, len(fakes) - 1)]
        loss = loss + F.relu(1.0 - r).mean() + F.relu(1.0 + f).mean()
    return loss / max(1, n)
