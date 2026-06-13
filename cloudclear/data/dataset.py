"""PyTorch Dataset classes for cloud-removal training and inference.

Supports both HDF5 (h5py) and the .npz fallback produced by patchify.py.
Augmentation uses albumentations when available, otherwise a lightweight numpy
augmentation pipeline that applies identical geometric transforms to image,
mask, and target.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..utils import HAS_H5PY, HAS_TORCH, get_logger
from .cloud_masks import generate_perlin_cloud_mask

log = get_logger("cloudclear.data.dataset")

if HAS_TORCH:
    import torch
    from torch.utils.data import Dataset
else:  # pragma: no cover - allows import without torch
    class Dataset:  # type: ignore
        pass


def _open_store(h5_path: str | Path):
    """Return (kind, handle) where kind is 'h5' or 'npz'."""
    p = Path(h5_path)
    if p.suffix == ".npz" or (not p.exists() and p.with_suffix(".npz").exists()):
        npz = p if p.suffix == ".npz" else p.with_suffix(".npz")
        return "npz", np.load(npz, allow_pickle=True)
    if HAS_H5PY:
        import h5py

        return "h5", h5py.File(p, "r")
    # last resort: maybe an npz exists next to it
    npz = p.with_suffix(".npz")
    if npz.exists():
        return "npz", np.load(npz, allow_pickle=True)
    raise FileNotFoundError(f"Cannot open dataset store at {h5_path}")


class CloudRemovalDataset(Dataset):
    """Dataset yielding (cloudy_image[4,H,W], clear_image[3,H,W], cloud_mask[1,H,W]).

    The 4th input channel is the cloud mask concatenated to the 3 spectral bands,
    matching the LaMa-style "image + mask" generator input.
    """

    def __init__(self, h5_path: str | Path, split: str = "train",
                 augment: bool = True, patch_size: int = 256):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for CloudRemovalDataset")
        self.split = split
        self.augment = augment and split == "train"
        self.patch_size = patch_size
        self.kind, self.store = _open_store(h5_path)

        if self.kind == "h5":
            grp = self.store[split]
            self.images = grp["images"]
            self.masks = grp["masks"]
            self.targets = grp["targets"]
        else:
            self.images = self.store[f"{split}_images"]
            self.masks = self.store[f"{split}_masks"]
            self.targets = self.store[f"{split}_targets"]

        self._aug = self._build_albu() if self.augment else None
        log.info("Dataset[%s]: %d samples (augment=%s, backend=%s)",
                 split, len(self), self.augment, self.kind)

    # -- augmentation -----------------------------------------------------
    def _build_albu(self):
        try:
            import albumentations as A  # noqa: F401

            self._has_albu = True
            import albumentations as A
            return A.Compose(
                [
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                    A.RandomBrightnessContrast(
                        brightness_limit=0.1, contrast_limit=0.1, p=0.3
                    ),
                ],
                additional_targets={"target": "image", "cmask": "mask"},
            )
        except Exception:  # noqa: BLE001
            self._has_albu = False
            return None

    def get_augmentation_pipeline(self):
        """Public accessor for the augmentation pipeline (albumentations.Compose
        or None if using the numpy fallback)."""
        return self._aug

    def _augment_numpy(self, img, tgt, mask, rng):
        # img,tgt: [H,W,C]; mask: [H,W]
        if rng.random() < 0.5:  # hflip
            img, tgt, mask = img[:, ::-1], tgt[:, ::-1], mask[:, ::-1]
        if rng.random() < 0.5:  # vflip
            img, tgt, mask = img[::-1], tgt[::-1], mask[::-1]
        k = int(rng.integers(0, 4))  # rot90
        if k:
            img = np.rot90(img, k)
            tgt = np.rot90(tgt, k)
            mask = np.rot90(mask, k)
        if rng.random() < 0.3:  # mild brightness/contrast (spectral-safe)
            b = 1.0 + rng.uniform(-0.1, 0.1)
            c = rng.uniform(-0.05, 0.05)
            img = np.clip(img * b + c, 0, 1)
            tgt = np.clip(tgt * b + c, 0, 1)
        return (np.ascontiguousarray(img), np.ascontiguousarray(tgt),
                np.ascontiguousarray(mask))

    # -- core -------------------------------------------------------------
    def __len__(self):
        return int(self.images.shape[0])

    def __getitem__(self, idx):
        img = np.asarray(self.images[idx], dtype=np.float32)    # [C,H,W] (cloudy)
        tgt = np.asarray(self.targets[idx], dtype=np.float32)   # [C,H,W] (clear)
        msk = np.asarray(self.masks[idx], dtype=np.float32)     # [1,H,W]

        C = img.shape[0]
        # to HWC for augmentation
        img_hwc = np.transpose(img, (1, 2, 0))
        tgt_hwc = np.transpose(tgt, (1, 2, 0))
        mask_hw = msk[0]

        rng = np.random.default_rng()

        # Optional: inject a fresh synthetic cloud mask 50% of the time during
        # training to enrich mask diversity (LaMa-style large-mask training).
        if self.augment and rng.random() < 0.5:
            extra = generate_perlin_cloud_mask(
                img_hwc.shape[0], img_hwc.shape[1],
                density=float(rng.uniform(0.1, 0.6)), rng=rng,
            )
            mask_hw = np.clip(mask_hw + extra, 0, 1)
            # where the new mask is cloudy but image was clear, whiten the input
            new_cloud = ((extra > 0.5) & (msk[0] < 0.5))[..., None]
            img_hwc = np.where(new_cloud, np.clip(img_hwc + 0.6, 0, 1), img_hwc)

        if self.augment:
            if self._aug is not None:
                out = self._aug(image=img_hwc, target=tgt_hwc, cmask=mask_hw)
                img_hwc, tgt_hwc, mask_hw = out["image"], out["target"], out["cmask"]
            else:
                img_hwc, tgt_hwc, mask_hw = self._augment_numpy(
                    img_hwc, tgt_hwc, mask_hw, rng
                )

        img = np.transpose(img_hwc, (2, 0, 1)).copy()
        tgt = np.transpose(tgt_hwc, (2, 0, 1)).copy()
        mask = mask_hw[None].astype(np.float32).copy()

        cloudy = torch.from_numpy(img).float()                 # [3,H,W]
        clear = torch.from_numpy(tgt).float()                  # [3,H,W]
        cloud_mask = torch.from_numpy(mask).float()            # [1,H,W]
        # generator input: spectral bands + mask
        cloudy_in = torch.cat([cloudy, cloud_mask], dim=0)     # [4,H,W]

        return {
            "cloudy": cloudy_in,        # [4,H,W]  (model input)
            "cloudy_rgb": cloudy,       # [3,H,W]  (for visualisation/disc input)
            "clear": clear,             # [3,H,W]  (target)
            "mask": cloud_mask,         # [1,H,W]
        }

    def close(self):
        try:
            if self.kind == "h5":
                self.store.close()
        except Exception:  # noqa: BLE001
            pass


class InferenceDataset(Dataset):
    """Dataset for single-scene sliding-window inference over a large GeoTIFF.

    Yields dicts with the patch tensor and its (y, x) top-left position so the
    caller can reassemble the scene.
    """

    def __init__(self, image_array: np.ndarray, mask_array: Optional[np.ndarray] = None,
                 patch_size: int = 256, overlap: int = 32):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for InferenceDataset")
        img = np.asarray(image_array, dtype=np.float32)
        if img.ndim == 2:
            img = img[None]
        if img.shape[0] not in (1, 3, 4) and img.shape[-1] in (1, 3, 4):
            img = np.transpose(img, (2, 0, 1))
        self.img = img
        self.C, self.H, self.W = img.shape
        self.patch_size = patch_size
        self.overlap = overlap

        if mask_array is None:
            mask_array = np.zeros((self.H, self.W), dtype=np.float32)
        mask_array = np.asarray(mask_array, dtype=np.float32)
        if mask_array.ndim == 3:
            mask_array = mask_array[0]
        self.mask = mask_array

        stride = max(1, patch_size - overlap)
        ys = list(range(0, max(1, self.H - patch_size + 1), stride))
        xs = list(range(0, max(1, self.W - patch_size + 1), stride))
        if self.H > patch_size and (self.H - patch_size) not in ys:
            ys.append(self.H - patch_size)
        if self.W > patch_size and (self.W - patch_size) not in xs:
            xs.append(self.W - patch_size)
        if self.H <= patch_size:
            ys = [0]
        if self.W <= patch_size:
            xs = [0]
        self.positions = [(y, x) for y in ys for x in xs]

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, idx):
        y, x = self.positions[idx]
        ps = self.patch_size
        ip = np.zeros((self.C, ps, ps), dtype=np.float32)
        mp = np.zeros((1, ps, ps), dtype=np.float32)
        ph = min(ps, self.H - y)
        pw = min(ps, self.W - x)
        ip[:, :ph, :pw] = self.img[:, y:y + ph, x:x + pw]
        mp[0, :ph, :pw] = self.mask[y:y + ph, x:x + pw]
        patch_in = torch.from_numpy(np.concatenate([ip, mp], axis=0)).float()
        return {"patch": patch_in, "y": y, "x": x, "ph": ph, "pw": pw}
