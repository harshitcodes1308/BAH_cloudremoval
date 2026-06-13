"""Generate a synthetic LISS-IV-like demo dataset.

Creates realistic 3-band multispectral (Green, Red, NIR) scenes with synthetic
clouds, saved as GeoTIFFs (or .npz fallback) with a valid EPSG:32645 georef.

Generates 100 cloud / cloud-free pairs by default:
  - 50 vegetation scenes (high NIR)
  - 30 water scenes (low NIR, low Red)
  - 20 urban scenes (moderate all bands)

Each pair: 1024x1024 (configurable), with cloudy + clear + mask outputs.

Usage:
    python scripts/create_synthetic_demo_data.py [--n 100] [--size 1024] [--out data/raw/synthetic_demo]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the package importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from cloudclear.data.cloud_masks import (  # noqa: E402
    apply_cloud_to_image,
    fractal_noise,
    generate_perlin_cloud_mask,
    set_seed,
)
from cloudclear.utils import get_logger, write_geotiff  # noqa: E402

log = get_logger("create_synthetic_demo_data")


def _structure(H, W, scale, rng):
    return fractal_noise(H, W, scale=scale, octaves=6, rng=rng)


def generate_vegetation_scene(H, W, rng):
    """NDVI ~ 0.6-0.8: high NIR, moderate Red, low-moderate Green."""
    base = _structure(H, W, rng.uniform(80, 160), rng)
    green = np.clip(0.18 + 0.18 * base + rng.normal(0, 0.02, (H, W)), 0, 1)
    red = np.clip(0.12 + 0.12 * base, 0, 1)
    nir = np.clip(0.55 + 0.30 * base, 0, 1)
    return np.stack([green, red, nir], axis=-1).astype(np.float32)


def generate_water_scene(H, W, rng):
    """Water: very low NIR, low Red, moderate Green."""
    base = _structure(H, W, rng.uniform(120, 200), rng)
    green = np.clip(0.10 + 0.12 * base, 0, 1)
    red = np.clip(0.06 + 0.06 * base, 0, 1)
    nir = np.clip(0.04 + 0.05 * base, 0, 1)
    # add a few brighter land patches
    land = (_structure(H, W, 60, rng) > 0.75).astype(np.float32)
    green = np.clip(green + 0.2 * land, 0, 1)
    nir = np.clip(nir + 0.4 * land, 0, 1)
    return np.stack([green, red, nir], axis=-1).astype(np.float32)


def generate_urban_scene(H, W, rng):
    """Urban: all bands moderate, lower NIR/Red contrast."""
    base = _structure(H, W, rng.uniform(40, 90), rng)
    grid = _structure(H, W, 20, rng)
    green = np.clip(0.30 + 0.20 * base + 0.05 * grid, 0, 1)
    red = np.clip(0.30 + 0.20 * base + 0.05 * grid, 0, 1)
    nir = np.clip(0.32 + 0.18 * base, 0, 1)
    return np.stack([green, red, nir], axis=-1).astype(np.float32)


def save_as_geotiff(array_hwc, output_path, crs="EPSG:32645"):
    """Save an [H, W, 3] array as a GeoTIFF ([3, H, W]) with a valid georef."""
    chw = np.transpose(np.asarray(array_hwc, dtype=np.float32), (2, 0, 1))
    transform = None
    try:
        from rasterio.transform import from_bounds

        H, W = array_hwc.shape[:2]
        # place the scene somewhere in NER India in UTM 45N meters
        transform = from_bounds(300000, 2600000, 300000 + W * 5.8,
                                2600000 + H * 5.8, W, H)
    except Exception:  # noqa: BLE001
        transform = None
    return write_geotiff(chw, output_path, crs=crs, transform=transform)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--out", default="data/raw/synthetic_demo")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    H = W = args.size

    out = Path(args.out)
    clear_dir = out / "clear"
    cloudy_dir = out / "cloudy"
    mask_dir = out / "mask"
    for d in (clear_dir, cloudy_dir, mask_dir):
        d.mkdir(parents=True, exist_ok=True)

    n = args.n
    n_veg = int(round(n * 0.5))
    n_water = int(round(n * 0.3))
    n_urban = n - n_veg - n_water
    plan = (["vegetation"] * n_veg + ["water"] * n_water + ["urban"] * n_urban)
    rng.shuffle(plan)

    densities = [0.1, 0.3, 0.6, 0.8]
    stats = {"vegetation": 0, "water": 0, "urban": 0}

    for i, kind in enumerate(plan):
        if kind == "vegetation":
            clear = generate_vegetation_scene(H, W, rng)
        elif kind == "water":
            clear = generate_water_scene(H, W, rng)
        else:
            clear = generate_urban_scene(H, W, rng)
        stats[kind] += 1

        density = float(densities[i % len(densities)])
        mask = generate_perlin_cloud_mask(H, W, density=density,
                                          scale=float(rng.uniform(80, 160)), rng=rng)
        cloudy, mask = apply_cloud_to_image(clear, mask, rng=rng)

        stem = f"{kind}_{i:04d}_cloud{int(density * 100):02d}"
        save_as_geotiff(clear, clear_dir / f"{stem}.tif")
        save_as_geotiff(cloudy, cloudy_dir / f"{stem}.tif")
        # mask saved as single-band
        write_geotiff(mask[None], mask_dir / f"{stem}.tif", crs="EPSG:32645")

        if (i + 1) % 10 == 0 or (i + 1) == n:
            log.info("Generated %d/%d scenes...", i + 1, n)

    log.info("Synthetic LISS-IV demo dataset complete:")
    log.info("  output dir : %s", out)
    log.info("  scenes     : %d (veg=%d water=%d urban=%d)",
             n, stats["vegetation"], stats["water"], stats["urban"])
    log.info("  size       : %dx%d, 3 bands (G,R,NIR), EPSG:32645", H, W)
    log.info("  cloud cover: cycling through %s", densities)

    # Drop one small sample into the demo assets for the Gradio app.
    try:
        demo_assets = Path(__file__).resolve().parents[1] / "demo" / "assets" / "sample_images"
        demo_assets.mkdir(parents=True, exist_ok=True)
        sample = generate_vegetation_scene(512, 512, rng)
        smask = generate_perlin_cloud_mask(512, 512, density=0.4, rng=rng)
        scloudy, smask = apply_cloud_to_image(sample, smask, rng=rng)
        save_as_geotiff(scloudy, demo_assets / "sample_cloudy.tif")
        save_as_geotiff(sample, demo_assets / "sample_clear.tif")
        # also a PNG preview
        from PIL import Image
        from cloudclear.utils import to_uint8

        # display as pseudo-RGB: NIR,R,G
        disp = np.stack([scloudy[..., 2], scloudy[..., 1], scloudy[..., 0]], axis=-1)
        Image.fromarray(to_uint8(disp)).save(demo_assets / "sample_cloudy.png")
        log.info("  demo sample: wrote %s", demo_assets / "sample_cloudy.png")
    except Exception as e:  # noqa: BLE001
        log.warning("Could not write demo sample: %s", e)


if __name__ == "__main__":
    main()
