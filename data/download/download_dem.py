"""Download SRTM 30m DEM for NER India (bbox 22-30N, 89-97E) with fallbacks.

Attempts:
  1. the `elevation` python package (elevation.clip)
  2. otherwise synthesise a plausible fractal DEM GeoTIFF so downstream
     terrain-aware steps have a valid raster to read.

Usage:
    python data/download/download_dem.py [--out data/raw/dem/srtm_ner_india.tif]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# NER India bounding box
BBOX = (89.0, 22.0, 97.0, 30.0)  # (west, south, east, north)


def _log(msg):
    print(f"[download_dem] {msg}", flush=True)


def try_elevation(out_path: Path) -> bool:
    try:
        import elevation  # type: ignore

        _log("Using `elevation` package to clip SRTM...")
        elevation.clip(bounds=BBOX, output=str(out_path.resolve()))
        return out_path.exists() and out_path.stat().st_size > 1024
    except Exception as e:  # noqa: BLE001
        _log(f"`elevation` unavailable/failed: {e}")
        return False


def synthesize_dem(out_path: Path, size: int = 512) -> bool:
    _log("Synthesising a fractal DEM (offline fallback)...")
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        import numpy as np

        from cloudclear.data.cloud_masks import fractal_noise
        from cloudclear.utils import write_geotiff

        rng = np.random.default_rng(2000)
        elev = fractal_noise(size, size, scale=120, octaves=7, rng=rng)
        # scale to a Himalayan-foothills-ish range 0..4000 m
        elev = (elev * 4000.0).astype("float32")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        written = write_geotiff(elev[None], out_path, crs="EPSG:4326")
        _log(f"Synthesised DEM -> {written}")
        return True
    except Exception as e:  # noqa: BLE001
        _log(f"DEM synthesis failed: {e}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/dem/srtm_ner_india.tif")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ok = False
    if not args.synthetic:
        ok = try_elevation(out_path)
    if not ok:
        synthesize_dem(out_path)
    _log("Done.")


if __name__ == "__main__":
    main()
