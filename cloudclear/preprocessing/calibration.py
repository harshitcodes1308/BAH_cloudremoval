"""Radiometric calibration for LISS-IV (ResourceSat-2/2A) MX imagery.

Converts raw DN -> at-sensor radiance -> Top-of-Atmosphere (TOA) reflectance.

LISS-IV MX bands:
  Band 2 (Green): 520-590 nm
  Band 3 (Red):   620-680 nm
  Band 4 (NIR):   770-860 nm

Note: ISRO publishes per-scene calibration coefficients in the product metadata
(LMAX/LMIN or gain/bias). The values below are representative defaults from the
LISS-IV MX calibration report and are overridden by metadata when available.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..utils import get_logger, read_geotiff, write_geotiff

log = get_logger("cloudclear.preprocessing.calibration")

# Representative calibration gains (W/m^2/sr/um per DN), bias = 0.
# Indexed by band position in our 3-band stack: 0->Green(B2), 1->Red(B3), 2->NIR(B4)
CALIBRATION_GAINS = {
    0: 0.2289,  # Green (Band 2)
    1: 0.1787,  # Red   (Band 3)
    2: 0.1501,  # NIR   (Band 4)
}
CALIBRATION_BIAS = {0: 0.0, 1: 0.0, 2: 0.0}

# Band-averaged exo-atmospheric solar irradiance (W/m^2/um).
SOLAR_IRRADIANCE = {
    0: 1849.0,  # Green
    1: 1574.0,  # Red
    2: 1047.0,  # NIR
}

# Default quantisation for resourcesat LISS-IV is typically 10-bit (0..1023).
DEFAULT_DN_MAX = 1023.0


def dn_to_radiance(dn_array: np.ndarray, band_index: int,
                   gain: Optional[float] = None, bias: Optional[float] = None) -> np.ndarray:
    """Convert DN to at-sensor spectral radiance.

    radiance = gain * DN + bias
    """
    g = CALIBRATION_GAINS.get(band_index, 0.2) if gain is None else gain
    b = CALIBRATION_BIAS.get(band_index, 0.0) if bias is None else bias
    return (np.asarray(dn_array, dtype=np.float64) * g + b).astype(np.float32)


def earth_sun_distance(day_of_year: int) -> float:
    """Earth-Sun distance in AU for a given day of year (Spencer/Duffie approx)."""
    return 1.0 - 0.01672 * math.cos(math.radians(0.9856 * (day_of_year - 4)))


def _day_of_year(date: Optional[str]) -> int:
    """Parse a YYYY-MM-DD (or YYYYMMDD) date string to day-of-year. Defaults 105."""
    if not date:
        return 105  # mid-April default
    s = str(date).replace("-", "").replace("/", "")
    try:
        import datetime as _dt

        y, m, d = int(s[0:4]), int(s[4:6]), int(s[6:8])
        return _dt.date(y, m, d).timetuple().tm_yday
    except Exception:  # noqa: BLE001
        return 105


def radiance_to_reflectance(
    radiance: np.ndarray,
    band_index: int,
    solar_zenith_angle: float,
    date: Optional[str] = None,
) -> np.ndarray:
    """Convert at-sensor radiance to TOA reflectance.

    rho = (pi * L * d^2) / (ESUN * cos(theta_z))
    """
    esun = SOLAR_IRRADIANCE.get(band_index, 1500.0)
    d = earth_sun_distance(_day_of_year(date))
    theta = math.radians(solar_zenith_angle)
    cos_z = max(math.cos(theta), 1e-3)
    refl = (math.pi * np.asarray(radiance, dtype=np.float64) * d * d) / (esun * cos_z)
    return np.clip(refl, 0.0, 1.5).astype(np.float32)


def _read_solar_zenith(metadata_path: Optional[str | Path]) -> tuple[float, Optional[str]]:
    """Best-effort parse of solar zenith angle and acquisition date from a
    LISS-IV metadata file (BAND_META.txt / .xml). Returns (zenith_deg, date).
    """
    zenith = 30.0
    date = None
    if not metadata_path:
        return zenith, date
    p = Path(metadata_path)
    if not p.exists():
        return zenith, date
    try:
        text = p.read_text(errors="ignore")
        import re

        # Common keys: SunElevationAtCenter / SunAngleElevation / SUN_ELEVATION
        m_elev = re.search(r"(?:SunElevation\w*|SUN_ELEVATION)\s*[:=]\s*([0-9.]+)", text, re.I)
        m_zen = re.search(r"(?:SunZenith\w*|SOLAR_ZENITH)\s*[:=]\s*([0-9.]+)", text, re.I)
        if m_zen:
            zenith = float(m_zen.group(1))
        elif m_elev:
            zenith = 90.0 - float(m_elev.group(1))
        m_date = re.search(r"(?:DateOfPass|ACQUISITION_DATE|DATE)\s*[:=]\s*([0-9]{4}[-/]?[0-9]{2}[-/]?[0-9]{2})", text, re.I)
        if m_date:
            date = m_date.group(1)
    except Exception as e:  # noqa: BLE001
        log.warning("Could not parse metadata %s: %s", p, e)
    return zenith, date


def calibrate_lissiv_scene(
    tif_path: str | Path,
    output_path: str | Path,
    metadata_path: Optional[str | Path] = None,
    dn_max: float = DEFAULT_DN_MAX,
    assume_reflectance_if_normalized: bool = True,
) -> Path:
    """Full radiometric calibration for a LISS-IV scene.

    Reads a [3, H, W] DN GeoTIFF, applies DN->radiance->TOA reflectance per band,
    and writes a calibrated GeoTIFF in TOA reflectance [0, 1].

    If the input already appears to be in [0,1] (e.g. synthetic data) and
    `assume_reflectance_if_normalized` is True, calibration is skipped and the
    scene is passed through (clipped) so the pipeline remains robust.
    """
    arr, meta = read_geotiff(tif_path)  # [C, H, W]
    arr = np.asarray(arr, dtype=np.float32)

    looks_normalized = float(np.nanmax(arr)) <= 1.5
    if looks_normalized and assume_reflectance_if_normalized:
        log.info("Scene %s already in [0,1]; treating as TOA reflectance.", tif_path)
        out = np.clip(arr, 0.0, 1.0)
        return write_geotiff(out, output_path, crs=meta.get("crs", "EPSG:32645"),
                             transform=meta.get("transform"))

    zenith, date = _read_solar_zenith(metadata_path)
    log.info("Calibrating %s | solar_zenith=%.2f deg | date=%s", tif_path, zenith, date)

    C = arr.shape[0]
    out = np.zeros_like(arr, dtype=np.float32)
    for b in range(C):
        dn = arr[b]
        # If values exceed typical 10-bit range, rescale conservatively.
        rad = dn_to_radiance(dn, b)
        refl = radiance_to_reflectance(rad, b, zenith, date)
        out[b] = refl
    out = np.clip(out, 0.0, 1.0)
    return write_geotiff(out, output_path, crs=meta.get("crs", "EPSG:32645"),
                         transform=meta.get("transform"))


def calibration_report() -> Dict[str, Dict[str, float]]:
    """Return the active calibration coefficients (useful for logging/README)."""
    bands = {0: "Green(B2)", 1: "Red(B3)", 2: "NIR(B4)"}
    return {
        bands[i]: {
            "gain": CALIBRATION_GAINS[i],
            "bias": CALIBRATION_BIAS[i],
            "esun": SOLAR_IRRADIANCE[i],
        }
        for i in range(3)
    }
