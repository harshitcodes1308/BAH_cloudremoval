"""Sliding-window inference for large scenes with Gaussian blend reconstruction."""
from __future__ import annotations

import numpy as np

from ..utils import HAS_TORCH, gaussian_window_2d, get_logger

log = get_logger("cloudclear.inference.sliding_window")


def sliding_window_inference(model, image, mask, patch_size: int = 256,
                             overlap: int = 32, device: str = "cpu",
                             batch_size: int = 4) -> np.ndarray:
    """Tile a large scene, run the model per tile, and blend with a Gaussian
    weight window to remove seam artifacts.

    Args:
        model: a CloudFormerGenerator (torch.nn.Module) in eval mode.
        image: [C, H, W] numpy array in [0,1] (C spectral bands).
        mask:  [H, W] or [1, H, W] binary cloud mask.
        Returns: [C, H, W] reconstructed numpy array in [0,1].
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch required for sliding_window_inference")
    import torch

    image = np.asarray(image, dtype=np.float32)
    if image.ndim == 2:
        image = image[None]
    C, H, W = image.shape
    mask = np.asarray(mask, dtype=np.float32)
    if mask.ndim == 3:
        mask = mask[0]

    stride = max(1, patch_size - overlap)
    ys = list(range(0, max(1, H - patch_size + 1), stride))
    xs = list(range(0, max(1, W - patch_size + 1), stride))
    if H > patch_size and (H - patch_size) not in ys:
        ys.append(H - patch_size)
    if W > patch_size and (W - patch_size) not in xs:
        xs.append(W - patch_size)
    if H <= patch_size:
        ys = [0]
    if W <= patch_size:
        xs = [0]

    out_c = getattr(model, "out_channels", C)
    canvas = np.zeros((out_c, H, W), dtype=np.float32)
    weight = np.zeros((1, H, W), dtype=np.float32)
    win = gaussian_window_2d(patch_size)[None]

    positions = [(y, x) for y in ys for x in xs]
    model.eval()
    with torch.no_grad():
        for i in range(0, len(positions), batch_size):
            batch_pos = positions[i:i + batch_size]
            batch = []
            metas = []
            for (y, x) in batch_pos:
                ph = min(patch_size, H - y)
                pw = min(patch_size, W - x)
                ip = np.zeros((C, patch_size, patch_size), dtype=np.float32)
                mp = np.zeros((1, patch_size, patch_size), dtype=np.float32)
                ip[:, :ph, :pw] = image[:, y:y + ph, x:x + pw]
                mp[0, :ph, :pw] = mask[y:y + ph, x:x + pw]
                inp = np.concatenate([ip, mp], axis=0)
                batch.append(inp)
                metas.append((y, x, ph, pw))
            tensor = torch.from_numpy(np.stack(batch)).float().to(device)
            pred = model(tensor).cpu().numpy()  # [B, out_c, ps, ps]
            for j, (y, x, ph, pw) in enumerate(metas):
                p = pred[j]
                canvas[:, y:y + ph, x:x + pw] += p[:, :ph, :pw] * win[:, :ph, :pw]
                weight[:, y:y + ph, x:x + pw] += win[:, :ph, :pw]
    weight = np.maximum(weight, 1e-6)
    return np.clip(canvas / weight, 0.0, 1.0).astype(np.float32)
