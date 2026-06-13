"""Build a cloud-texture / cloud-mask library.

Generates a library of procedural cloud masks (Perlin + elliptical) usable as a
mask bank during training, and optionally attempts to fetch a few real
cloud-like reference images. Procedural generation always succeeds offline.

Usage:
    python data/download/download_cloud_textures.py [--out data/raw/cloud_textures] [--n 100]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _log(msg):
    print(f"[cloud_textures] {msg}", flush=True)


def generate_library(out_dir: Path, n: int = 100) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import numpy as np
    from PIL import Image

    from cloudclear.data.cloud_masks import (
        generate_elliptical_cloud_mask,
        generate_perlin_cloud_mask,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    H = W = 256
    made = 0
    for i in range(n):
        if i % 2 == 0:
            density = float(rng.uniform(0.1, 0.9))
            m = generate_perlin_cloud_mask(H, W, density=density,
                                           scale=float(rng.uniform(60, 140)), rng=rng)
        else:
            m = generate_elliptical_cloud_mask(
                H, W, n_clouds=int(rng.integers(2, 8)), rng=rng
            )
        Image.fromarray((m * 255).astype("uint8")).save(out_dir / f"cloudmask_{i:04d}.png")
        made += 1
    _log(f"Generated {made} procedural cloud masks in {out_dir}")
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/cloud_textures")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    generate_library(Path(args.out), args.n)
    _log("Done.")


if __name__ == "__main__":
    main()
