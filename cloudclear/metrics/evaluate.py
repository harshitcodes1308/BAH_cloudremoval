"""Image-quality metrics for reconstructed multispectral imagery.

All functions accept numpy arrays or torch tensors in [C, H, W] or [H, W, C]
layout (or [H, W] for single band) and return Python floats. scikit-image is
used when available; otherwise robust numpy implementations are used.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ..utils import HAS_SKIMAGE, get_logger

log = get_logger("cloudclear.metrics")


# ---------------------------------------------------------------------------
# normalisation helpers
# ---------------------------------------------------------------------------
def _to_numpy_chw(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x[None, ...]
    elif x.ndim == 3 and x.shape[-1] in (1, 3, 4) and x.shape[0] not in (1, 3, 4):
        x = np.transpose(x, (2, 0, 1))
    return x


def _hwc(x) -> np.ndarray:
    x = _to_numpy_chw(x)
    return np.transpose(x, (1, 2, 0))


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def compute_psnr(pred, target, data_range: float = 1.0) -> float:
    """Peak Signal-to-Noise Ratio (dB). Higher is better."""
    p = _to_numpy_chw(pred)
    t = _to_numpy_chw(target)
    if HAS_SKIMAGE:
        from skimage.metrics import peak_signal_noise_ratio as psnr_fn

        try:
            return float(psnr_fn(t, p, data_range=data_range))
        except Exception:  # noqa: BLE001
            pass
    mse = np.mean((p - t) ** 2)
    if mse <= 1e-12:
        return 100.0
    return float(20 * np.log10(data_range) - 10 * np.log10(mse))


def compute_ssim(pred, target, data_range: float = 1.0) -> float:
    """Structural Similarity Index. Closer to 1 is better."""
    p = _hwc(pred)
    t = _hwc(target)
    if HAS_SKIMAGE:
        from skimage.metrics import structural_similarity as ssim_fn

        try:
            ch_axis = 2 if p.ndim == 3 and p.shape[2] > 1 else None
            return float(
                ssim_fn(t, p, data_range=data_range, channel_axis=ch_axis)
            )
        except TypeError:
            # older skimage: multichannel kwarg
            try:
                return float(ssim_fn(t, p, data_range=data_range,
                                     multichannel=(p.ndim == 3)))
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001
            pass
    return _ssim_numpy(p, t, data_range)


def _ssim_numpy(p: np.ndarray, t: np.ndarray, data_range: float) -> float:
    """Global SSIM (single-window) numpy fallback, averaged over channels."""
    if p.ndim == 2:
        p, t = p[..., None], t[..., None]
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    vals = []
    for c in range(p.shape[2]):
        a, b = p[..., c], t[..., c]
        mu_a, mu_b = a.mean(), b.mean()
        va, vb = a.var(), b.var()
        cov = ((a - mu_a) * (b - mu_b)).mean()
        s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / \
            ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
        vals.append(s)
    return float(np.mean(vals))


def compute_sam(pred, target, eps: float = 1e-8) -> float:
    """Spectral Angle Mapper, mean angle in DEGREES. Lower is better (0 = ideal)."""
    p = _to_numpy_chw(pred)
    t = _to_numpy_chw(target)
    C = p.shape[0]
    pv = p.reshape(C, -1)
    tv = t.reshape(C, -1)
    dot = np.sum(pv * tv, axis=0)
    np_ = np.sqrt(np.sum(pv ** 2, axis=0))
    nt = np.sqrt(np.sum(tv ** 2, axis=0))
    denom = np_ * nt + eps
    cos = np.clip(dot / denom, -1.0, 1.0)
    valid = denom > eps
    if not np.any(valid):
        return 0.0
    angles = np.arccos(cos[valid])
    return float(np.degrees(np.mean(angles)))


def compute_ergas(pred, target, scale: float = 5.8, l_bands: int = 3,
                  eps: float = 1e-8) -> float:
    """ERGAS global quality measure. Lower is better.

    ERGAS = 100/scale * sqrt( mean_b( RMSE_b^2 / mean_b^2 ) )
    Here `scale` is interpreted as the high/low resolution ratio.
    """
    p = _to_numpy_chw(pred)
    t = _to_numpy_chw(target)
    C = p.shape[0]
    total = 0.0
    n = 0
    for b in range(C):
        rmse2 = np.mean((p[b] - t[b]) ** 2)
        mu = np.mean(t[b])
        if abs(mu) < eps:
            continue
        total += rmse2 / (mu ** 2)
        n += 1
    if n == 0:
        return 0.0
    return float(100.0 / scale * np.sqrt(total / n))


def compute_sre(pred, target, eps: float = 1e-8) -> float:
    """Signal-to-Reconstruction Error ratio (dB). Higher is better.

    SRE = 10 * log10( mean(target^2) / MSE ).
    """
    p = _to_numpy_chw(pred)
    t = _to_numpy_chw(target)
    mse = np.mean((p - t) ** 2)
    signal = np.mean(t ** 2)
    if mse < eps:
        return 100.0
    return float(10 * np.log10((signal + eps) / mse))


def compute_all_metrics(pred, target, only_cloud_region: bool = False,
                        cloud_mask: Optional[np.ndarray] = None,
                        data_range: float = 1.0) -> Dict[str, float]:
    """Compute all metrics. If only_cloud_region, restrict to cloud_mask>0.5.

    Note: restricting PSNR/SSIM to a non-rectangular region is approximated by
    masking pixels (set outside-region pixels equal in both), which mainly
    affects SAM/ERGAS/SRE; spatial metrics still computed on the full frame.
    """
    p = _to_numpy_chw(pred).astype(np.float64)
    t = _to_numpy_chw(target).astype(np.float64)

    if only_cloud_region and cloud_mask is not None:
        m = np.asarray(cloud_mask, dtype=np.float64)
        if m.ndim == 3:
            m = m[0] if m.shape[0] == 1 else m.mean(0)
        sel = m > 0.5
        if sel.sum() > 0:
            # build masked copies where non-cloud pixels are identical
            pm = p.copy()
            tm = t.copy()
            for b in range(p.shape[0]):
                pm[b][~sel] = tm[b][~sel]
            p_metric, t_metric = pm, tm
        else:
            p_metric, t_metric = p, t
    else:
        p_metric, t_metric = p, t

    return {
        "PSNR": round(compute_psnr(p_metric, t_metric, data_range), 4),
        "SSIM": round(compute_ssim(p_metric, t_metric, data_range), 4),
        "SAM": round(compute_sam(p_metric, t_metric), 4),
        "ERGAS": round(compute_ergas(p_metric, t_metric), 4),
        "SRE": round(compute_sre(p_metric, t_metric), 4),
    }
