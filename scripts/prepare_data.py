"""One-command data preparation: ingest scenes, generate synthetic cloud pairs
where needed, extract patches, and pack into an HDF5 (or .npz) dataset.

Sources handled (auto-detected, all optional):
  * data/raw/synthetic_demo/{cloudy,clear,mask}/*.tif   (from create_synthetic_demo_data)
  * data/raw/rice_dataset/**                              (cloudy/ground_truth pairs or PNGs)
  * data/raw/sentinel2/{cloudy,clear,mask}/*             (from download_sen2)
  * --lissiv_dir <dir> of LISS-IV GeoTIFFs               (clouds synthesised on the fly)

Usage:
    python scripts/prepare_data.py --output_dir data/ --patch_size 256
    python scripts/prepare_data.py --output_dir data/ --lissiv_dir /path/to/lissiv/tifs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from cloudclear.data.cloud_masks import (  # noqa: E402
    apply_cloud_to_image,
    generate_perlin_cloud_mask,
)
from cloudclear.preprocessing.patchify import create_hdf5_dataset  # noqa: E402
from cloudclear.utils import get_logger, read_geotiff, write_geotiff  # noqa: E402

log = get_logger("prepare_data")


def _load_image_any(path: Path) -> np.ndarray:
    """Load a PNG/JPG/TIF/NPZ as [C,H,W] float32 in [0,1]."""
    if path.suffix.lower() in (".tif", ".tiff", ".npz"):
        arr, _ = read_geotiff(path)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.max() > 1.5:
            arr = arr / max(1.0, float(arr.max()))
        return arr
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return np.transpose(img, (2, 0, 1))


def _stage_triples_to_workdir(cloudy, clear, mask, work, stem):
    """Write a (cloudy, clear, mask) triple into the staging work dirs."""
    write_geotiff(cloudy, work["cloudy"] / f"{stem}.tif", crs="EPSG:32645")
    write_geotiff(clear, work["clear"] / f"{stem}.tif", crs="EPSG:32645")
    write_geotiff(mask[None] if mask.ndim == 2 else mask,
                  work["mask"] / f"{stem}.tif", crs="EPSG:32645")


def collect_synthetic_demo(root: Path, work, rng) -> int:
    src = root / "raw" / "synthetic_demo"
    if not (src / "cloudy").exists():
        return 0
    n = 0
    cloudy_files = sorted((src / "cloudy").glob("*.tif")) + sorted((src / "cloudy").glob("*.npz"))
    for cf in cloudy_files:
        stem = cf.stem
        clear_f = (src / "clear" / cf.name)
        mask_f = (src / "mask" / cf.name)
        if not clear_f.exists():
            continue
        cloudy = _load_image_any(cf)
        clear = _load_image_any(clear_f)
        if mask_f.exists():
            mask = _load_image_any(mask_f)
            mask = mask[0] if mask.ndim == 3 else mask
        else:
            mask = generate_perlin_cloud_mask(cloudy.shape[-2], cloudy.shape[-1],
                                              density=0.3, rng=rng)
        _stage_triples_to_workdir(cloudy, clear, mask, work, f"syn_{stem}")
        n += 1
    log.info("synthetic_demo: staged %d triples", n)
    return n


def collect_rice(root: Path, work, rng) -> int:
    src = root / "raw" / "rice_dataset"
    if not src.exists():
        return 0
    # find cloudy/clear pairs by common folder names
    cloudy_dirs = [p for p in src.rglob("*") if p.is_dir() and
                   any(k in p.name.lower() for k in ("cloud", "cloudy", "input"))]
    clear_dirs = [p for p in src.rglob("*") if p.is_dir() and
                  any(k in p.name.lower() for k in ("ground", "truth", "clear", "label", "free"))]
    n = 0
    if cloudy_dirs and clear_dirs:
        cdir = cloudy_dirs[0]
        gdir = clear_dirs[0]
        cfiles = sorted([p for p in cdir.glob("*") if p.suffix.lower() in (".png", ".jpg", ".tif")])
        for cf in cfiles:
            gf = gdir / cf.name
            if not gf.exists():
                # try matching by stem
                cand = list(gdir.glob(cf.stem + ".*"))
                gf = cand[0] if cand else None
            if not gf:
                continue
            cloudy = _load_image_any(cf)
            clear = _load_image_any(gf)
            mask = _approx_mask_from_pair(cloudy, clear)
            _stage_triples_to_workdir(cloudy, clear, mask, work, f"rice_{cf.stem}")
            n += 1
    else:
        # treat all PNGs as clear images, synthesise clouds
        pngs = sorted(src.rglob("*.png"))
        for p in pngs[:300]:
            if "mask" in p.name.lower():
                continue
            clear = _load_image_any(p)
            mask = generate_perlin_cloud_mask(clear.shape[-2], clear.shape[-1],
                                              density=float(rng.uniform(0.15, 0.6)), rng=rng)
            chw = clear
            hwc = np.transpose(chw, (1, 2, 0))
            cloudy_hwc, mask = apply_cloud_to_image(hwc, mask, rng=rng)
            cloudy = np.transpose(cloudy_hwc, (2, 0, 1))
            _stage_triples_to_workdir(cloudy, clear, mask, work, f"rice_{p.stem}")
            n += 1
    log.info("rice_dataset: staged %d triples", n)
    return n


def collect_sentinel2(root: Path, work, rng) -> int:
    src = root / "raw" / "sentinel2"
    if not (src / "cloudy").exists() and not (src / "clear").exists():
        return 0
    n = 0
    clear_files = sorted((src / "clear").glob("*")) if (src / "clear").exists() else []
    for gf in clear_files:
        if gf.suffix.lower() not in (".png", ".jpg", ".tif", ".npz"):
            continue
        clear = _load_image_any(gf)
        cf = src / "cloudy" / gf.name
        mf = src / "mask" / gf.name
        if cf.exists():
            cloudy = _load_image_any(cf)
            mask = _load_image_any(mf)[0] if mf.exists() else _approx_mask_from_pair(cloudy, clear)
        else:
            mask = generate_perlin_cloud_mask(clear.shape[-2], clear.shape[-1],
                                              density=float(rng.uniform(0.15, 0.6)), rng=rng)
            cloudy_hwc, mask = apply_cloud_to_image(np.transpose(clear, (1, 2, 0)), mask, rng=rng)
            cloudy = np.transpose(cloudy_hwc, (2, 0, 1))
        _stage_triples_to_workdir(cloudy, clear, mask, work, f"s2_{gf.stem}")
        n += 1
    log.info("sentinel2: staged %d triples", n)
    return n


def collect_lissiv(lissiv_dir: Path, work, rng) -> int:
    if not lissiv_dir or not Path(lissiv_dir).exists():
        return 0
    lissiv_dir = Path(lissiv_dir)
    files = [p for p in lissiv_dir.rglob("*") if p.suffix.lower() in (".tif", ".tiff", ".npz")]
    n = 0
    for f in files:
        clear = _load_image_any(f)
        if clear.shape[0] > 3:
            clear = clear[:3]
        elif clear.shape[0] < 3:
            clear = np.repeat(clear[:1], 3, axis=0)
        mask = generate_perlin_cloud_mask(clear.shape[-2], clear.shape[-1],
                                          density=float(rng.uniform(0.15, 0.6)), rng=rng)
        cloudy_hwc, mask = apply_cloud_to_image(np.transpose(clear, (1, 2, 0)), mask, rng=rng)
        cloudy = np.transpose(cloudy_hwc, (2, 0, 1))
        _stage_triples_to_workdir(cloudy, clear, mask, work, f"lissiv_{f.stem}")
        n += 1
    log.info("lissiv: staged %d real scenes (clouds synthesised)", n)
    return n


def _approx_mask_from_pair(cloudy: np.ndarray, clear: np.ndarray) -> np.ndarray:
    """Estimate a cloud mask as the bright difference between cloudy and clear."""
    if cloudy.shape != clear.shape:
        H = min(cloudy.shape[-2], clear.shape[-2])
        W = min(cloudy.shape[-1], clear.shape[-1])
        cloudy = cloudy[..., :H, :W]
        clear = clear[..., :H, :W]
    diff = np.mean(np.abs(cloudy - clear), axis=0)
    thr = max(0.12, float(np.quantile(diff, 0.7)))
    return (diff > thr).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="data/")
    ap.add_argument("--patch_size", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=32)
    ap.add_argument("--lissiv_dir", default=None)
    ap.add_argument("--min_cloud_pct", type=float, default=0.02)
    ap.add_argument("--max_cloud_pct", type=float, default=0.98)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.output_dir)
    rng = np.random.default_rng(args.seed)

    # staging work dirs (flat per-source triples for create_hdf5_dataset)
    stage = root / "processed" / "_stage"
    work = {
        "cloudy": stage / "cloudy",
        "clear": stage / "clear",
        "mask": stage / "mask",
    }
    for d in work.values():
        d.mkdir(parents=True, exist_ok=True)

    total = 0
    total += collect_synthetic_demo(root, work, rng)
    total += collect_rice(root, work, rng)
    total += collect_sentinel2(root, work, rng)
    total += collect_lissiv(args.lissiv_dir, work, rng)

    if total == 0:
        log.warning("No source data found. Generating a minimal synthetic set inline.")
        from cloudclear.data.cloud_masks import fractal_noise

        for i in range(30):
            clear = np.stack([fractal_noise(256, 256, scale=90, rng=rng) for _ in range(3)])
            mask = generate_perlin_cloud_mask(256, 256, density=float(rng.uniform(0.2, 0.6)), rng=rng)
            cloudy_hwc, mask = apply_cloud_to_image(np.transpose(clear, (1, 2, 0)), mask, rng=rng)
            cloudy = np.transpose(cloudy_hwc, (2, 0, 1))
            _stage_triples_to_workdir(cloudy, clear, mask, work, f"inline_{i:03d}")
            total += 1

    log.info("Total staged scenes: %d. Extracting patches -> HDF5...", total)

    out_path = root / "processed" / "patches" / "dataset.h5"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = create_hdf5_dataset(
        image_dir=work["cloudy"],
        mask_dir=work["mask"],
        target_dir=work["clear"],
        output_h5_path=out_path,
        patch_size=args.patch_size,
        overlap=args.overlap,
        min_cloud_pct=args.min_cloud_pct,
        max_cloud_pct=args.max_cloud_pct,
        seed=args.seed,
    )

    # dataset statistics
    _print_stats(written)
    log.info("Data preparation complete -> %s", written)


def _print_stats(path: Path):
    from cloudclear.utils import HAS_H5PY

    path = Path(path)
    log.info("=== Dataset statistics ===")
    if HAS_H5PY and path.suffix in (".h5", ".hdf5"):
        import h5py

        with h5py.File(path, "r") as f:
            for split in f.keys():
                imgs = f[split]["images"]
                log.info("  %-5s: %d patches, shape %s", split, imgs.shape[0],
                         tuple(imgs.shape[1:]))
    else:
        npz = path if path.suffix == ".npz" else path.with_suffix(".npz")
        data = np.load(npz, allow_pickle=True)
        for split in ("train", "val", "test"):
            key = f"{split}_images"
            if key in data:
                log.info("  %-5s: %d patches, shape %s", split,
                         data[key].shape[0], tuple(data[key].shape[1:]))


if __name__ == "__main__":
    main()
