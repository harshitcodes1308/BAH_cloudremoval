"""High-level inference engine: load a checkpoint and run cloud removal on
single patches or full georeferenced scenes.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from ..utils import (
    HAS_CV2,
    HAS_SCIPY,
    HAS_TORCH,
    get_logger,
    read_geotiff,
    select_device,
    write_geotiff,
)
from .sliding_window import sliding_window_inference

log = get_logger("cloudclear.inference.infer")


class CloudClearInference:
    """Load a trained CloudFormer and run inference.

    The engine is robust to a missing checkpoint (uses a randomly-initialised
    model and warns) so the demo still launches end-to-end.
    """

    def __init__(self, checkpoint_path: Optional[str | Path] = None,
                 device: str = "auto", patch_size: int = 256, overlap: int = 32):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for CloudClearInference")
        import torch  # noqa: F401
        from ..models.cloudformer import CloudFormerGenerator, count_parameters

        self.device = select_device(device)
        self.patch_size = patch_size
        self.overlap = overlap
        self.cfg = {}

        in_ch, out_ch, base, depth, ratio = 4, 3, 64, 8, 0.75
        ckpt = None
        if checkpoint_path and Path(checkpoint_path).exists():
            ckpt = self._load_ckpt(checkpoint_path)
            mcfg = ckpt.get("model_config", {}) if isinstance(ckpt, dict) else {}
            in_ch = mcfg.get("in_channels", in_ch)
            out_ch = mcfg.get("out_channels", out_ch)
            base = mcfg.get("base_channels", base)
            depth = mcfg.get("depth", depth)
            ratio = mcfg.get("ffc_ratio", ratio)

        self.model = CloudFormerGenerator(
            in_channels=in_ch, out_channels=out_ch, base_channels=base,
            depth=depth, ffc_ratio=ratio,
        ).to(self.device)

        if ckpt is not None:
            self._load_weights(ckpt)
            log.info("Loaded checkpoint %s", checkpoint_path)
        else:
            log.warning("No checkpoint at %s; using randomly-initialised model.",
                        checkpoint_path)

        self.model.eval()
        self.n_params = count_parameters(self.model)
        log.info("Inference model ready on %s (%.2fM params)",
                 self.device, self.n_params / 1e6)

    # -- loading ----------------------------------------------------------
    def _load_ckpt(self, path):
        import torch

        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except Exception:  # noqa: BLE001 - older torch lacks weights_only
            return torch.load(path, map_location="cpu")

    def _load_weights(self, ckpt):
        state = None
        if isinstance(ckpt, dict):
            for key in ("ema_generator", "generator", "model", "state_dict", "G"):
                if key in ckpt:
                    state = ckpt[key]
                    break
            if state is None and all(isinstance(v, np.ndarray) is False for v in ckpt.values()):
                state = ckpt
        else:
            state = ckpt
        if state is not None:
            try:
                self.model.load_state_dict(state, strict=False)
            except Exception as e:  # noqa: BLE001
                log.warning("Partial/failed weight load: %s", e)

    # -- prediction -------------------------------------------------------
    def predict_patch(self, cloudy_patch: np.ndarray,
                      cloud_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Predict a cloud-free patch.

        cloudy_patch: [C,H,W] or [H,W,C] in [0,1].
        cloud_mask:   [H,W] binary (auto-generated if None).
        Returns [C,H,W] in [0,1].
        """
        import torch

        img = np.asarray(cloudy_patch, dtype=np.float32)
        if img.ndim == 3 and img.shape[-1] in (1, 3, 4) and img.shape[0] not in (1, 3, 4):
            img = np.transpose(img, (2, 0, 1))
        if img.ndim == 2:
            img = img[None]
        C, H, W = img.shape

        if cloud_mask is None:
            cloud_mask = self.auto_generate_cloud_mask(img)
        mask = np.asarray(cloud_mask, dtype=np.float32)
        if mask.ndim == 3:
            mask = mask[0]

        inp = np.concatenate([img, mask[None]], axis=0)[None]  # [1,C+1,H,W]
        with torch.no_grad():
            t = torch.from_numpy(inp).float().to(self.device)
            out = self.model(t).cpu().numpy()[0]
        return np.clip(out, 0.0, 1.0)

    def predict_scene(self, geotiff_path: str | Path, output_path: str | Path,
                      cloud_mask_path: Optional[str | Path] = None) -> Path:
        """Full-scene prediction with sliding window, preserving georeferencing."""
        arr, meta = read_geotiff(geotiff_path)
        arr = np.asarray(arr, dtype=np.float32)
        if float(arr.max()) > 1.5:  # likely DN; normalise conservatively
            arr = arr / max(1.0, float(arr.max()))

        if cloud_mask_path and Path(cloud_mask_path).exists():
            mask, _ = read_geotiff(cloud_mask_path)
            mask = mask[0] if mask.ndim == 3 else mask
        else:
            mask = self.auto_generate_cloud_mask(arr)

        recon = sliding_window_inference(
            self.model, arr, mask, self.patch_size, self.overlap,
            device=self.device,
        )
        out = write_geotiff(recon, output_path, crs=meta.get("crs", "EPSG:32645"),
                            transform=meta.get("transform"),
                            nodata=meta.get("nodata"))
        log.info("Wrote reconstructed scene -> %s", out)
        return out

    # -- cloud masking ----------------------------------------------------
    def auto_generate_cloud_mask(self, image_array: np.ndarray) -> np.ndarray:
        """Automatic cloud mask via brightness + low NDVI heuristics.

        Clouds are bright across bands and spectrally flat (low NDVI). Uses
        morphological cleanup when scipy/cv2 are available.
        Returns binary [H, W].
        """
        img = np.asarray(image_array, dtype=np.float32)
        if img.ndim == 3 and img.shape[-1] in (1, 3, 4) and img.shape[0] not in (1, 3, 4):
            img = np.transpose(img, (2, 0, 1))
        if img.ndim == 2:
            img = img[None]
        C = img.shape[0]

        brightness = img.mean(axis=0)
        # bands assumed (Green, Red, NIR)
        if C >= 3:
            red = img[1]
            nir = img[2]
            ndvi = (nir - red) / (nir + red + 1e-6)
        else:
            ndvi = np.zeros_like(brightness)

        bthr = float(np.quantile(brightness, 0.75))
        bthr = max(bthr, 0.55)
        mask = ((brightness > bthr) & (ndvi < 0.2)).astype(np.float32)

        mask = self._morph_cleanup(mask)
        return mask

    def _morph_cleanup(self, mask: np.ndarray) -> np.ndarray:
        if HAS_SCIPY:
            from scipy import ndimage

            m = mask > 0.5
            m = ndimage.binary_opening(m, iterations=1)
            m = ndimage.binary_closing(m, iterations=2)
            m = ndimage.binary_dilation(m, iterations=1)
            return m.astype(np.float32)
        if HAS_CV2:
            import cv2

            k = np.ones((3, 3), np.uint8)
            m = (mask > 0.5).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
            return m.astype(np.float32)
        return (mask > 0.5).astype(np.float32)
