"""Synthetic cloud mask & cloud appearance generation.

All functions are pure-numpy (with optional scipy/cv2 acceleration) so they run
in any environment. Procedural Perlin/fractal noise is implemented from scratch
to avoid a hard dependency on the `noise` package.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from ..utils import HAS_CV2, HAS_SCIPY, get_logger

log = get_logger("cloudclear.data.cloud_masks")

# A module-level RNG so results are controllable yet not globally seeded.
_RNG = np.random.default_rng()


def set_seed(seed: int) -> None:
    global _RNG
    _RNG = np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Noise primitives
# ---------------------------------------------------------------------------
def _smooth(t: np.ndarray) -> np.ndarray:
    # Perlin fade curve 6t^5 - 15t^4 + 10t^3
    return t * t * t * (t * (t * 6 - 15) + 10)


def _value_noise(H: int, W: int, period: int, rng: np.random.Generator) -> np.ndarray:
    """Single-octave value noise via bilinear interpolation of a coarse grid."""
    period = max(2, int(period))
    gh = H // period + 2
    gw = W // period + 2
    grid = rng.random((gh, gw)).astype(np.float32)

    ys = np.linspace(0, gh - 1.0001, H).astype(np.float32)
    xs = np.linspace(0, gw - 1.0001, W).astype(np.float32)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    fy = _smooth(ys - y0)[:, None]
    fx = _smooth(xs - x0)[None, :]

    g00 = grid[np.ix_(y0, x0)]
    g01 = grid[np.ix_(y0, x0 + 1)]
    g10 = grid[np.ix_(y0 + 1, x0)]
    g11 = grid[np.ix_(y0 + 1, x0 + 1)]

    top = g00 * (1 - fx) + g01 * fx
    bot = g10 * (1 - fx) + g11 * fx
    return top * (1 - fy) + bot * fy


def fractal_noise(
    H: int,
    W: int,
    scale: float = 100.0,
    octaves: int = 6,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Fractal (fBm) value noise in [0,1], shape [H, W]."""
    rng = rng or _RNG
    noise = np.zeros((H, W), dtype=np.float32)
    amplitude = 1.0
    total_amp = 0.0
    period = max(2.0, float(scale))
    freq_period = period
    for _ in range(max(1, octaves)):
        noise += amplitude * _value_noise(H, W, int(round(freq_period)), rng)
        total_amp += amplitude
        amplitude *= persistence
        freq_period = max(2.0, freq_period / lacunarity)
    noise /= total_amp + 1e-8
    noise -= noise.min()
    noise /= noise.max() + 1e-8
    return noise.astype(np.float32)


def _gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img
    if HAS_SCIPY:
        from scipy.ndimage import gaussian_filter

        return gaussian_filter(img, sigma=sigma).astype(np.float32)
    if HAS_CV2:
        import cv2

        k = int(max(3, round(sigma * 3) * 2 + 1))
        return cv2.GaussianBlur(img.astype(np.float32), (k, k), sigma)
    # separable box-blur fallback (approximate Gaussian)
    out = img.astype(np.float32)
    radius = max(1, int(round(sigma)))
    kernel = np.ones(2 * radius + 1, dtype=np.float32)
    kernel /= kernel.sum()
    for axis in (0, 1):
        out = np.apply_along_axis(
            lambda m: np.convolve(m, kernel, mode="same"), axis, out
        )
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Cloud masks
# ---------------------------------------------------------------------------
def generate_perlin_cloud_mask(
    H: int,
    W: int,
    scale: float = 100.0,
    octaves: int = 6,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    density: float = 0.5,
    soft: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate a realistic cloud mask using fractal (Perlin-like) noise.

    Args:
        density: target fraction of cloudy pixels (0.1 sparse .. 0.9 overcast).
        soft: if True, return a soft [0,1] mask (edges feathered) instead of binary.

    Returns:
        np.ndarray [H, W], binary {0,1} (or float [0,1] if soft=True).
    """
    rng = rng or _RNG
    field = fractal_noise(H, W, scale, octaves, persistence, lacunarity, rng)
    density = float(np.clip(density, 0.01, 0.99))
    # threshold so that ~density fraction is above it
    thresh = np.quantile(field, 1.0 - density)
    if soft:
        # feather around the threshold
        width = 0.08
        mask = np.clip((field - (thresh - width)) / (2 * width), 0.0, 1.0)
        return _gaussian_blur(mask, sigma=max(1.0, min(H, W) / 256.0)).astype(np.float32)
    mask = (field >= thresh).astype(np.float32)
    mask = _gaussian_blur(mask, sigma=1.0)
    return (mask >= 0.5).astype(np.float32)


def generate_elliptical_cloud_mask(
    H: int,
    W: int,
    n_clouds: int = 5,
    size_range: Tuple[int, int] = (50, 200),
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate a cloud mask composed of soft elliptical blobs."""
    rng = rng or _RNG
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    mask = np.zeros((H, W), dtype=np.float32)
    for _ in range(max(1, n_clouds)):
        cy = rng.uniform(0, H)
        cx = rng.uniform(0, W)
        ry = rng.uniform(size_range[0], size_range[1]) / 2.0
        rx = rng.uniform(size_range[0], size_range[1]) / 2.0
        theta = rng.uniform(0, np.pi)
        ct, st = np.cos(theta), np.sin(theta)
        xr = (xx - cx) * ct + (yy - cy) * st
        yr = -(xx - cx) * st + (yy - cy) * ct
        ellipse = (xr / (rx + 1e-6)) ** 2 + (yr / (ry + 1e-6)) ** 2
        blob = np.exp(-ellipse * 1.5)
        mask = np.maximum(mask, blob)
    # add fractal texture so edges aren't perfectly smooth
    texture = fractal_noise(H, W, scale=40, octaves=4, rng=rng)
    mask = mask * (0.6 + 0.4 * texture)
    mask = _gaussian_blur(mask, sigma=2.0)
    return (mask >= 0.4).astype(np.float32)


def load_real_cloud_mask_from_dataset(dataset_dir: str | Path) -> Optional[np.ndarray]:
    """Load a real cloud mask from a 38-Cloud / SPARCS style dataset directory.

    Looks for files whose names contain 'mask', 'gt', or 'cloud'. Returns a
    single binary mask [H, W] in [0,1], or None if nothing usable is found.
    """
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        return None
    candidates: List[Path] = []
    for ext in ("*.png", "*.tif", "*.tiff", "*.jpg"):
        for p in dataset_dir.rglob(ext):
            name = p.name.lower()
            if any(k in name for k in ("mask", "gt", "cloud")):
                candidates.append(p)
    if not candidates:
        return None
    pick = candidates[_RNG.integers(0, len(candidates))]
    try:
        from PIL import Image

        arr = np.asarray(Image.open(pick).convert("L"), dtype=np.float32) / 255.0
        return (arr >= 0.5).astype(np.float32)
    except Exception as e:  # noqa: BLE001
        log.warning("Failed to load real cloud mask %s: %s", pick, e)
        return None


# ---------------------------------------------------------------------------
# Applying clouds to imagery
# ---------------------------------------------------------------------------
def generate_cloud_shadow_mask(
    cloud_mask: np.ndarray,
    solar_azimuth: float = 135.0,
    shadow_length_px: int = 30,
) -> np.ndarray:
    """Generate a cloud shadow mask by shifting the cloud mask along the solar
    azimuth direction. Returns a soft [0,1] shadow mask [H, W].
    """
    H, W = cloud_mask.shape
    az = np.deg2rad(solar_azimuth)
    # shadow falls opposite to the sun direction
    dx = int(round(-np.sin(az) * shadow_length_px))
    dy = int(round(np.cos(az) * shadow_length_px))
    shadow = np.zeros_like(cloud_mask, dtype=np.float32)
    ys, xs = np.nonzero(cloud_mask > 0.5)
    nys = np.clip(ys + dy, 0, H - 1)
    nxs = np.clip(xs + dx, 0, W - 1)
    shadow[nys, nxs] = 1.0
    shadow = _gaussian_blur(shadow, sigma=max(2.0, shadow_length_px / 6.0))
    shadow *= (1.0 - cloud_mask)  # don't shadow where the cloud itself is
    if shadow.max() > 0:
        shadow /= shadow.max()
    return shadow.astype(np.float32)


def apply_cloud_to_image(
    clear_image: np.ndarray,
    cloud_mask: np.ndarray,
    cloud_intensity_range: Tuple[float, float] = (0.8, 1.0),
    add_shadow: bool = True,
    solar_azimuth: float = 135.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Overlay a realistic cloud appearance onto a clear image.

    Args:
        clear_image: [H, W, C] float in [0,1].
        cloud_mask:  [H, W] binary or soft mask in [0,1].
        cloud_intensity_range: 1.0 = opaque white cloud, 0.8 = semi-transparent.

    Returns:
        (cloudy_image [H, W, C], cloud_mask [H, W]) both float in [0,1].
    """
    rng = rng or _RNG
    img = np.asarray(clear_image, dtype=np.float32).copy()
    if img.ndim == 2:
        img = img[..., None]
    H, W, C = img.shape

    mask = np.asarray(cloud_mask, dtype=np.float32)
    if mask.shape != (H, W):
        mask = _resize(mask, (H, W))

    # Soften the mask to get a per-pixel opacity (alpha).
    alpha = _gaussian_blur(mask, sigma=1.5)
    alpha = np.clip(alpha, 0.0, 1.0)

    lo, hi = cloud_intensity_range
    intensity = rng.uniform(lo, hi)

    # Cloud colour: bright, slightly textured high-reflectance.
    base_cloud = rng.uniform(0.82, 1.0)
    cloud_texture = fractal_noise(H, W, scale=60, octaves=5, rng=rng)
    cloud_color = np.clip(base_cloud * (0.9 + 0.15 * cloud_texture), 0.0, 1.0)
    cloud_layer = np.repeat(cloud_color[..., None], C, axis=2)

    # Optional shadow: darkens nearby pixels.
    if add_shadow:
        shadow = generate_cloud_shadow_mask(
            (mask >= 0.5).astype(np.float32),
            solar_azimuth=solar_azimuth,
            shadow_length_px=max(8, int(0.05 * min(H, W))),
        )
        shadow_strength = rng.uniform(0.25, 0.5)
        img = img * (1.0 - shadow_strength * shadow[..., None])

    # Alpha-composite the cloud over the (possibly shadowed) image.
    a = (alpha * intensity)[..., None]
    cloudy = img * (1.0 - a) + cloud_layer * a
    cloudy = np.clip(cloudy, 0.0, 1.0)

    out_mask = (mask >= 0.5).astype(np.float32)
    if C == 1:
        cloudy = cloudy[..., 0]
    return cloudy.astype(np.float32), out_mask


def _resize(arr: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize a 2D array to (H, W). Uses cv2 if available, else numpy."""
    H, W = size
    if arr.shape == (H, W):
        return arr
    if HAS_CV2:
        import cv2

        return cv2.resize(arr.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    # nearest-neighbour numpy fallback
    ys = np.clip((np.arange(H) * arr.shape[0] / H).astype(int), 0, arr.shape[0] - 1)
    xs = np.clip((np.arange(W) * arr.shape[1] / W).astype(int), 0, arr.shape[1] - 1)
    return arr[np.ix_(ys, xs)].astype(np.float32)
