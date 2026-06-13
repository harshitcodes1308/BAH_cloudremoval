"""Patch extraction, seamless reconstruction, and dataset packing.

Creates an HDF5 dataset when h5py is available, otherwise transparently writes
a compressed .npz "shard" set with the same logical structure so the rest of
the pipeline (Dataset class) works unchanged.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from ..utils import (
    HAS_H5PY,
    chw_to_hwc,
    gaussian_window_2d,
    get_logger,
    hwc_to_chw,
    read_geotiff,
)

log = get_logger("cloudclear.preprocessing.patchify")


def extract_patches(
    image_array: np.ndarray,
    mask_array: np.ndarray,
    patch_size: int = 256,
    overlap: int = 32,
    min_cloud_pct: float = 0.05,
    max_cloud_pct: float = 0.95,
    target_array: Optional[np.ndarray] = None,
) -> List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]:
    """Extract overlapping patches from a scene/mask (and optional target) pair.

    Accepts arrays as [C, H, W] or [H, W, C]; returns patches as [C, ph, pw].
    Filters by cloud fraction in (min_cloud_pct, max_cloud_pct).

    Returns a list of (image_patch, mask_patch, target_patch_or_None).
    """
    img = _as_chw(image_array)
    msk = _as_chw(mask_array)
    tgt = _as_chw(target_array) if target_array is not None else None

    C, H, W = img.shape
    if msk.shape[0] != 1:
        msk = msk[:1]
    stride = max(1, patch_size - overlap)

    patches = []
    ys = list(range(0, max(1, H - patch_size + 1), stride))
    xs = list(range(0, max(1, W - patch_size + 1), stride))
    # ensure right/bottom edges are covered
    if H > patch_size and (H - patch_size) not in ys:
        ys.append(H - patch_size)
    if W > patch_size and (W - patch_size) not in xs:
        xs.append(W - patch_size)
    if H <= patch_size:
        ys = [0]
    if W <= patch_size:
        xs = [0]

    for y in ys:
        for x in xs:
            ip = img[:, y:y + patch_size, x:x + patch_size]
            mp = msk[:, y:y + patch_size, x:x + patch_size]
            if ip.shape[1:] != (patch_size, patch_size):
                ip = _pad_to(ip, patch_size)
                mp = _pad_to(mp, patch_size)
            cloud_frac = float(mp.mean())
            if cloud_frac < min_cloud_pct or cloud_frac > max_cloud_pct:
                continue
            tp = None
            if tgt is not None:
                tp = tgt[:, y:y + patch_size, x:x + patch_size]
                if tp.shape[1:] != (patch_size, patch_size):
                    tp = _pad_to(tp, patch_size)
            patches.append((ip.astype(np.float32), mp.astype(np.float32),
                            None if tp is None else tp.astype(np.float32)))
    return patches


def reconstruct_from_patches(
    patches: List[np.ndarray],
    original_shape: Tuple[int, int, int],
    patch_size: int = 256,
    overlap: int = 32,
) -> np.ndarray:
    """Reassemble a full scene [C, H, W] from processed patches using a Gaussian
    weight window for seamless blending. `patches` must be in row-major order
    matching extract_patches' iteration.
    """
    C, H, W = original_shape
    stride = max(1, patch_size - overlap)
    canvas = np.zeros((C, H, W), dtype=np.float32)
    weight = np.zeros((1, H, W), dtype=np.float32)
    win = gaussian_window_2d(patch_size)[None, ...]  # [1, ps, ps]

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

    idx = 0
    for y in ys:
        for x in xs:
            if idx >= len(patches):
                break
            p = _as_chw(patches[idx])
            idx += 1
            ph = min(patch_size, H - y)
            pw = min(patch_size, W - x)
            canvas[:, y:y + ph, x:x + pw] += p[:, :ph, :pw] * win[:, :ph, :pw]
            weight[:, y:y + ph, x:x + pw] += win[:, :ph, :pw]
    weight = np.maximum(weight, 1e-6)
    return (canvas / weight).astype(np.float32)


def create_hdf5_dataset(
    image_dir: str | Path,
    mask_dir: str | Path,
    output_h5_path: str | Path,
    patch_size: int = 256,
    overlap: int = 32,
    target_dir: Optional[str | Path] = None,
    splits: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    min_cloud_pct: float = 0.05,
    max_cloud_pct: float = 0.95,
    seed: int = 42,
) -> Path:
    """Process scene/mask(/target) triples into a packed dataset.

    File naming convention (matched by stem):
        <image_dir>/<stem>.tif       cloudy image (or clear if target_dir given)
        <mask_dir>/<stem>.tif        cloud mask
        <target_dir>/<stem>.tif      cloud-free target (optional)

    If target_dir is None, the image itself is used as both cloudy and target
    (useful when masks define synthetic holes). Writes HDF5 if h5py present,
    else an .npz fallback at the same stem.
    """
    image_dir, mask_dir = Path(image_dir), Path(mask_dir)
    target_dir = Path(target_dir) if target_dir else None
    rng = np.random.default_rng(seed)

    pairs = _match_triples(image_dir, mask_dir, target_dir)
    if not pairs:
        raise FileNotFoundError(
            f"No matching image/mask pairs found in {image_dir} & {mask_dir}"
        )
    log.info("Found %d scene triples; extracting patches...", len(pairs))

    all_imgs, all_masks, all_targets = [], [], []
    for img_p, msk_p, tgt_p in pairs:
        img, _ = read_geotiff(img_p)
        msk, _ = read_geotiff(msk_p)
        tgt = read_geotiff(tgt_p)[0] if tgt_p else None
        patches = extract_patches(
            img, msk, patch_size, overlap, min_cloud_pct, max_cloud_pct, tgt
        )
        for ip, mp, tp in patches:
            all_imgs.append(ip)
            all_masks.append(mp)
            all_targets.append(tp if tp is not None else ip)

    n = len(all_imgs)
    if n == 0:
        raise RuntimeError(
            "0 patches passed the cloud-fraction filter. Loosen min/max_cloud_pct."
        )
    log.info("Extracted %d patches.", n)

    imgs = np.stack(all_imgs).astype(np.float32)      # [N, C, ps, ps]
    masks = np.stack(all_masks).astype(np.float32)    # [N, 1, ps, ps]
    targets = np.stack(all_targets).astype(np.float32)

    perm = rng.permutation(n)
    imgs, masks, targets = imgs[perm], masks[perm], targets[perm]

    tr, va, _ = splits
    n_tr = int(n * tr)
    n_va = int(n * va)
    idx = {
        "train": slice(0, n_tr),
        "val": slice(n_tr, n_tr + n_va),
        "test": slice(n_tr + n_va, n),
    }

    out = Path(output_h5_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if HAS_H5PY:
        import h5py

        with h5py.File(out, "w") as f:
            for split, sl in idx.items():
                g = f.create_group(split)
                g.create_dataset("images", data=imgs[sl], compression="gzip")
                g.create_dataset("masks", data=masks[sl], compression="gzip")
                g.create_dataset("targets", data=targets[sl], compression="gzip")
            f.attrs["patch_size"] = patch_size
            f.attrs["n_total"] = n
        log.info("Wrote HDF5 dataset -> %s (train=%d val=%d test=%d)",
                 out, n_tr, n_va, n - n_tr - n_va)
        return out

    # npz fallback
    npz = out.with_suffix(".npz")
    save_kwargs = {}
    for split, sl in idx.items():
        save_kwargs[f"{split}_images"] = imgs[sl]
        save_kwargs[f"{split}_masks"] = masks[sl]
        save_kwargs[f"{split}_targets"] = targets[sl]
    save_kwargs["patch_size"] = np.array(patch_size)
    np.savez_compressed(npz, **save_kwargs)
    log.warning("h5py unavailable; wrote NPZ fallback -> %s", npz)
    return npz


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _as_chw(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 2:
        return a[None, ...]
    if a.ndim == 3:
        # decide layout: prefer CHW if first dim small
        if a.shape[0] in (1, 2, 3, 4) and a.shape[0] < a.shape[-1]:
            return a
        if a.shape[-1] in (1, 2, 3, 4):
            return hwc_to_chw(a)
        return a
    raise ValueError(f"Unsupported array shape {a.shape}")


def _pad_to(a: np.ndarray, size: int) -> np.ndarray:
    C, h, w = a.shape
    out = np.zeros((C, size, size), dtype=a.dtype)
    out[:, :h, :w] = a[:, :min(h, size), :min(w, size)]
    return out


def _match_triples(image_dir: Path, mask_dir: Path,
                   target_dir: Optional[Path]):
    triples = []
    exts = (".tif", ".tiff", ".png", ".npz")
    images = sorted(
        p for p in image_dir.glob("*") if p.suffix.lower() in exts
    )
    for img_p in images:
        stem = img_p.stem
        msk_p = _find(mask_dir, stem)
        if msk_p is None:
            continue
        tgt_p = _find(target_dir, stem) if target_dir else None
        triples.append((img_p, msk_p, tgt_p))
    return triples


def _find(d: Optional[Path], stem: str) -> Optional[Path]:
    if d is None:
        return None
    # try exact stem and common suffix variants
    candidates = [stem, stem.replace("_cloudy", ""), stem + "_mask",
                  stem.replace("_cloudy", "_mask"), stem.replace("_image", "_mask")]
    for ext in (".tif", ".tiff", ".png", ".npz"):
        for c in candidates:
            p = d / f"{c}{ext}"
            if p.exists():
                return p
    # fallback: any file containing the stem
    for p in d.glob("*"):
        if stem in p.stem:
            return p
    return None
