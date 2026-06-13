"""Shared utilities: config loading, device selection, optional-dependency
handling, and a pure-numpy GeoTIFF fallback so the pipeline runs even when
rasterio / GDAL are unavailable.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=os.environ.get("CLOUDCLEAR_LOGLEVEL", "INFO"),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


log = get_logger("cloudclear.utils")

# ---------------------------------------------------------------------------
# Optional dependency probing
# ---------------------------------------------------------------------------
def _try_import(name: str):
    try:
        return __import__(name)
    except Exception:  # noqa: BLE001 - we genuinely want any failure to be soft
        return None


def have(module_name: str) -> bool:
    """Return True if a module can be imported."""
    return _try_import(module_name) is not None


HAS_TORCH = have("torch")
HAS_RASTERIO = have("rasterio")
HAS_CV2 = have("cv2")
HAS_SKIMAGE = have("skimage")
HAS_H5PY = have("h5py")
HAS_YAML = have("yaml")
HAS_SCIPY = have("scipy")
HAS_MATPLOTLIB = have("matplotlib")


# ---------------------------------------------------------------------------
# Config loading (YAML with a minimal JSON-ish fallback)
# ---------------------------------------------------------------------------
def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML config. Falls back to a tiny hand-rolled parser if PyYAML
    is unavailable so the project keeps working in stripped environments.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if HAS_YAML:
        import yaml

        return yaml.safe_load(text)
    log.warning("PyYAML not installed; using minimal fallback parser for %s", path)
    return _minimal_yaml_parse(text)


def _minimal_yaml_parse(text: str) -> Dict[str, Any]:
    """A *very* small indent-based YAML subset parser.

    Supports nested mappings and simple list items ('- value'). Sufficient for
    train_config.yaml. Not a general YAML implementation.
    """
    root: Dict[str, Any] = {}
    stack: list[Tuple[int, Any]] = [(-1, root)]
    last_key_stack: list[Tuple[int, str, Dict]] = []

    def coerce(v: str) -> Any:
        v = v.strip()
        if v == "":
            return None
        if v.lower() in ("true", "false"):
            return v.lower() == "true"
        try:
            if "." in v or "e" in v.lower():
                return float(v)
            return int(v)
        except ValueError:
            return v.strip('"').strip("'")

    for raw in text.splitlines():
        if not raw.strip() or raw.strip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        line = raw.strip()

        while stack and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]

        if line.startswith("- "):
            val = coerce(line[2:])
            if not isinstance(parent, list):
                # convert the most recent key's value into a list
                if last_key_stack:
                    _, k, container = last_key_stack[-1]
                    if not isinstance(container.get(k), list):
                        container[k] = []
                    container[k].append(val)
            else:
                parent.append(val)
            continue

        if ":" in line:
            key, _, rest = line.partition(":")
            key = key.strip()
            rest = rest.strip()
            if rest == "":
                new_map: Dict[str, Any] = {}
                if isinstance(parent, dict):
                    parent[key] = new_map
                stack.append((indent, new_map))
                last_key_stack.append((indent, key, parent))
            else:
                if isinstance(parent, dict):
                    parent[key] = coerce(rest)
    return root


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------
def select_device(preference: str = "auto"):
    """Return a torch.device, preferring cuda > cpu (MPS opt-in only).

    NOTE: CloudFormer relies on torch.fft.rfft2/irfft2 inside its Fourier units.
    Apple MPS historically lacks complete FFT support, so the 'auto' path skips
    MPS to avoid runtime errors. Pass preference='mps' to force it.

    Returns the string 'cpu' if torch is unavailable (callers needing torch
    should guard on HAS_TORCH first).
    """
    if not HAS_TORCH:
        return "cpu"
    import torch

    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# GeoTIFF I/O with pure-numpy .npz fallback
# ---------------------------------------------------------------------------
# When rasterio is present we read/write real GeoTIFFs. When it is not, we
# transparently store arrays + a tiny sidecar of geo-metadata in an .npz file
# but keep the user-facing ".tif" path, so the rest of the pipeline is unaware.

def _npz_path_for(path: str | Path) -> Path:
    """Map a requested raster path to its .npz sidecar (suffix replaced)."""
    return Path(path).with_suffix(".npz")


def write_geotiff(
    array: np.ndarray,
    path: str | Path,
    crs: str = "EPSG:32645",
    transform: Optional[Any] = None,
    nodata: Optional[float] = None,
) -> Path:
    """Write a [C, H, W] (or [H, W]) array as a GeoTIFF.

    Falls back to an .npz sidecar (kept beside the requested path) if rasterio
    is not available. Returns the actual path written.
    """
    array = np.asarray(array)
    if array.ndim == 2:
        array = array[None, ...]
    count, height, width = array.shape
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if HAS_RASTERIO:
        import rasterio
        from rasterio.transform import from_bounds

        if transform is None:
            transform = from_bounds(0, 0, width, height, width, height)
        profile = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": count,
            "dtype": "float32" if array.dtype.kind == "f" else array.dtype.name,
            "crs": crs,
            "transform": transform,
        }
        if nodata is not None:
            profile["nodata"] = nodata
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(array.astype(profile["dtype"]))
        return path

    # Fallback: store as a .npz sidecar (replacing the .tif suffix). No marker
    # file is written, so directory globs see exactly one file per raster.
    npz = _npz_path_for(path)
    np.savez_compressed(
        npz,
        array=array.astype(np.float32),
        crs=np.array(crs),
        nodata=np.array(np.nan if nodata is None else nodata),
    )
    return npz


def read_geotiff(path: str | Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Read a GeoTIFF (or .npz fallback) -> (array [C,H,W] float32, meta dict).

    meta contains keys: crs, transform, nodata (best-effort).
    """
    path = Path(path)
    npz_sidecar = _npz_path_for(path)
    if HAS_RASTERIO and path.suffix == ".tif" and path.exists() and _looks_like_real_tif(path):
        import rasterio

        with rasterio.open(path) as src:
            arr = src.read().astype(np.float32)
            meta = {
                "crs": str(src.crs) if src.crs else "EPSG:32645",
                "transform": src.transform,
                "nodata": src.nodata,
                "width": src.width,
                "height": src.height,
            }
        return arr, meta

    # fallback path: prefer an explicit .npz, else the sidecar of the .tif
    if path.suffix == ".npz" and path.exists():
        npz = path
    elif npz_sidecar.exists():
        npz = npz_sidecar
    else:
        raise FileNotFoundError(
            f"Could not read {path} (no readable tif and no {npz_sidecar})"
        )
    data = np.load(npz, allow_pickle=True)
    arr = data["array"].astype(np.float32)
    nodata = float(data["nodata"]) if "nodata" in data else None
    if nodata is not None and np.isnan(nodata):
        nodata = None
    meta = {
        "crs": str(data["crs"]) if "crs" in data else "EPSG:32645",
        "transform": None,
        "nodata": nodata,
        "width": arr.shape[-1],
        "height": arr.shape[-2],
    }
    return arr, meta


def _looks_like_real_tif(path: Path) -> bool:
    """Detect our npz-fallback marker masquerading as a .tif."""
    try:
        with open(path, "rb") as f:
            head = f.read(32)
        return not head.startswith(b"CLOUDCLEAR_NPZ_FALLBACK")
    except OSError:
        return True


# ---------------------------------------------------------------------------
# Misc numeric helpers
# ---------------------------------------------------------------------------
def to_uint8(img: np.ndarray) -> np.ndarray:
    """Scale a float [0,1] (or arbitrary) image to uint8 [0,255], per-image
    robust min/max stretch when values fall outside [0,1].
    """
    img = np.asarray(img, dtype=np.float32)
    if img.size == 0:
        return img.astype(np.uint8)
    lo, hi = float(np.nanmin(img)), float(np.nanmax(img))
    if hi <= 1.0 + 1e-6 and lo >= -1e-6:
        out = np.clip(img, 0.0, 1.0)
    else:
        out = (img - lo) / (hi - lo + 1e-8)
    return (out * 255.0 + 0.5).astype(np.uint8)


def chw_to_hwc(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3 and img.shape[0] in (1, 3, 4):
        return np.transpose(img, (1, 2, 0))
    return img


def hwc_to_chw(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3 and img.shape[-1] in (1, 3, 4):
        return np.transpose(img, (2, 0, 1))
    return img


def gaussian_window_2d(size: int, sigma_scale: float = 0.25) -> np.ndarray:
    """A 2D Gaussian weight window for seamless patch blending."""
    sigma = max(1.0, size * sigma_scale)
    ax = np.arange(size) - (size - 1) / 2.0
    g = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    w = np.outer(g, g)
    w /= w.max() + 1e-8
    return w.astype(np.float32)
