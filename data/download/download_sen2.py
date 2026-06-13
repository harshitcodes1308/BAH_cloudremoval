"""Download SEN2-MTC (Sentinel-2 Multi-Temporal Cloudy) patches with fallback.

Primary source: Zenodo record 6806610.
If Zenodo is unreachable, synthesise Sentinel-2-like cloud-free patches and
apply synthetic cloud textures so the pipeline keeps working offline.

Usage:
    python data/download/download_sen2.py [--out data/raw/sentinel2] [--n 200]
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ZENODO_RECORD = "https://zenodo.org/record/6806610"
ZENODO_API = "https://zenodo.org/api/records/6806610"


def _log(msg):
    print(f"[download_sen2] {msg}", flush=True)


def try_zenodo(out_dir: Path, max_files: int = 3) -> bool:
    try:
        import json

        _log(f"Querying Zenodo API {ZENODO_API} ...")
        with urllib.request.urlopen(ZENODO_API, timeout=20) as resp:  # noqa: S310
            meta = json.loads(resp.read().decode("utf-8"))
        files = meta.get("files", [])
        if not files:
            _log("No files listed on Zenodo record.")
            return False
        got = 0
        for f in files[:max_files]:
            url = f.get("links", {}).get("self") or f.get("links", {}).get("download")
            name = f.get("key", "sen2_file")
            if not url:
                continue
            dest = out_dir / name
            _log(f"Downloading {name} ...")
            urllib.request.urlretrieve(url, dest)  # noqa: S310
            if dest.stat().st_size > 1024:
                got += 1
        return got > 0
    except Exception as e:  # noqa: BLE001
        _log(f"Zenodo download failed: {e}")
        return False


def synthesize_sen2_like(out_dir: Path, n: int = 200) -> bool:
    _log(f"Synthesising {n} Sentinel-2-like patches (offline fallback)...")
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        import numpy as np
        from PIL import Image

        from cloudclear.data.cloud_masks import (
            apply_cloud_to_image,
            fractal_noise,
            generate_perlin_cloud_mask,
        )

        clear_dir = out_dir / "clear"
        cloudy_dir = out_dir / "cloudy"
        mask_dir = out_dir / "mask"
        for d in (clear_dir, cloudy_dir, mask_dir):
            d.mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(7)
        H = W = 256
        for i in range(n):
            img = np.zeros((H, W, 3), dtype=np.float32)
            for c in range(3):
                img[..., c] = fractal_noise(H, W, scale=rng.uniform(40, 120), rng=rng)
            # bias channels to look like vegetation/water/land mixes
            img[..., 2] = np.clip(img[..., 2] * 1.2, 0, 1)  # NIR
            density = float(rng.choice([0.1, 0.25, 0.4, 0.6, 0.8]))
            mask = generate_perlin_cloud_mask(H, W, density=density, rng=rng)
            cloudy, mask = apply_cloud_to_image(img, mask, rng=rng)
            Image.fromarray((img * 255).astype("uint8")).save(clear_dir / f"s2_{i:04d}.png")
            Image.fromarray((cloudy * 255).astype("uint8")).save(cloudy_dir / f"s2_{i:04d}.png")
            Image.fromarray((mask * 255).astype("uint8")).save(mask_dir / f"s2_{i:04d}.png")
        _log(f"Synthesised into {out_dir}")
        return True
    except Exception as e:  # noqa: BLE001
        _log(f"Synthesis failed: {e}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/sentinel2")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ok = False
    if not args.synthetic:
        ok = try_zenodo(out_dir)
    if not ok:
        _log("Falling back to synthetic Sentinel-2-like data.")
        synthesize_sen2_like(out_dir, args.n)

    count = sum(1 for _ in out_dir.rglob("*.png")) + sum(1 for _ in out_dir.rglob("*.tif"))
    _log(f"Total files under {out_dir}: {count}")
    _log("Done.")


if __name__ == "__main__":
    main()
