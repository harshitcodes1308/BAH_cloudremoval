"""CloudClear Gradio demo.

Four tabs:
  1. Single Image    - upload a cloudy image (PNG/JPG/TIF), remove clouds.
  2. Multi-temporal  - fuse a cloudy scene with 1-2 cloud-free references.
  3. Model Comparison- baseline (median/reference fill) vs CloudFormer.
  4. About           - architecture & metrics.

Robust to a missing checkpoint (uses a randomly-initialised model and warns).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from cloudclear.utils import get_logger, to_uint8  # noqa: E402

log = get_logger("demo")

CHECKPOINT = "outputs/checkpoints/best.pt"

# Lazy globals
_inferencer = None


def get_inferencer():
    global _inferencer
    if _inferencer is None:
        from cloudclear.inference.infer import CloudClearInference

        ckpt = CHECKPOINT if Path(CHECKPOINT).exists() else None
        _inferencer = CloudClearInference(checkpoint_path=ckpt, device="auto")
    return _inferencer


# ---------------------------------------------------------------------------
# image helpers
# ---------------------------------------------------------------------------
def _read_upload_to_chw(upload) -> np.ndarray:
    """Accept a Gradio numpy image (H,W,3) or a filepath (TIFF) -> [3,H,W] in [0,1]
    in (G,R,NIR) convention.

    For an RGB PNG/JPG we interpret R->R, G->G, B->NIR-approx so the pipeline has
    a 3-band multispectral-like input.
    """
    if upload is None:
        return None
    if isinstance(upload, str):
        path = Path(upload)
        if path.suffix.lower() in (".tif", ".tiff", ".npz"):
            from cloudclear.utils import read_geotiff

            arr, _ = read_geotiff(path)
            arr = np.asarray(arr, dtype=np.float32)
            if arr.max() > 1.5:
                arr = arr / max(1.0, float(arr.max()))
            if arr.shape[0] >= 3:
                return arr[:3]
            return np.repeat(arr[:1], 3, axis=0)
        from PIL import Image

        upload = np.asarray(Image.open(path).convert("RGB"))
    arr = np.asarray(upload, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.max() > 1.5:
        arr = arr / 255.0
    # interpret RGB upload as (G,R,NIR): R->R(idx1), G->G(idx0), B->NIR(idx2)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    chw = np.stack([g, r, b], axis=0)  # (G,R,NIR)
    return chw.astype(np.float32)


def _to_display(chw: np.ndarray) -> np.ndarray:
    """(G,R,NIR) [3,H,W] -> display RGB uint8 using (NIR,R,G)."""
    if chw.ndim == 2:
        return to_uint8(chw)
    g, r, nir = chw[0], chw[1], chw[2] if chw.shape[0] >= 3 else chw[0]
    disp = np.stack([nir, r, g], axis=-1)
    return to_uint8(disp)


# ---------------------------------------------------------------------------
# tab callbacks
# ---------------------------------------------------------------------------
def process_single_image(cloudy_image_upload, cloud_mask_upload=None, auto_mask=True):
    if cloudy_image_upload is None:
        return None, None, {"error": "Please upload a cloudy image."}
    try:
        inf = get_inferencer()
        chw = _read_upload_to_chw(cloudy_image_upload)
        H, W = chw.shape[-2:]

        if (not auto_mask) and cloud_mask_upload is not None:
            m = np.asarray(cloud_mask_upload, dtype=np.float32)
            if m.ndim == 3:
                m = m.mean(-1)
            if m.max() > 1.5:
                m = m / 255.0
            mask = (m > 0.5).astype(np.float32)
        else:
            mask = inf.auto_generate_cloud_mask(chw)

        recon = inf.predict_patch(chw, mask) if max(H, W) <= 512 else \
            _scene_predict(inf, chw, mask)

        # metrics vs the cloudy input (no GT available) — report self-consistency
        from cloudclear.metrics.evaluate import compute_all_metrics

        metrics = compute_all_metrics(recon, chw, only_cloud_region=True, cloud_mask=mask)
        metrics["cloud_cover_pct"] = round(float(mask.mean()) * 100, 2)

        diff = np.abs(recon - chw).mean(0)
        diff_disp = to_uint8(diff / (diff.max() + 1e-6))
        # colourise diff
        diff_rgb = np.stack([diff_disp, np.zeros_like(diff_disp), 255 - diff_disp], axis=-1)

        return _to_display(recon), diff_rgb, metrics
    except Exception as e:  # noqa: BLE001
        log.exception("single image failed")
        return None, None, {"error": str(e)}


def _scene_predict(inf, chw, mask):
    from cloudclear.inference.sliding_window import sliding_window_inference

    return sliding_window_inference(inf.model, chw, mask, inf.patch_size,
                                    inf.overlap, device=inf.device)


def process_multitemporal(cloudy_image, ref_image_1, ref_image_2=None):
    if cloudy_image is None or ref_image_1 is None:
        return None, {"error": "Upload a cloudy image and at least one reference."}
    try:
        inf = get_inferencer()
        cloudy = _read_upload_to_chw(cloudy_image)
        ref1 = _read_upload_to_chw(ref_image_1)
        refs = [ref1]
        if ref_image_2 is not None:
            refs.append(_read_upload_to_chw(ref_image_2))

        H, W = cloudy.shape[-2:]
        refs = [_resize_chw(r, H, W) for r in refs]
        mask = inf.auto_generate_cloud_mask(cloudy)

        # temporal reference fill in cloudy regions, then refine with the model
        ref_stack = np.stack(refs, axis=0)
        ref_fill = np.median(ref_stack, axis=0)
        composite = cloudy * (1 - mask)[None] + ref_fill * mask[None]
        recon = inf.predict_patch(composite, mask) if max(H, W) <= 512 else \
            _scene_predict(inf, composite, mask)

        from cloudclear.metrics.evaluate import compute_all_metrics

        metrics = compute_all_metrics(recon, ref_fill, only_cloud_region=True, cloud_mask=mask)
        metrics["n_references"] = len(refs)
        metrics["cloud_cover_pct"] = round(float(mask.mean()) * 100, 2)
        return _to_display(recon), metrics
    except Exception as e:  # noqa: BLE001
        log.exception("multitemporal failed")
        return None, {"error": str(e)}


def model_comparison(cloudy_image):
    if cloudy_image is None:
        return None, None, {"error": "Please upload a cloudy image."}
    try:
        inf = get_inferencer()
        chw = _read_upload_to_chw(cloudy_image)
        H, W = chw.shape[-2:]
        mask = inf.auto_generate_cloud_mask(chw)

        # Baseline: telea-like simple fill = neighbourhood mean inside the mask.
        baseline = _baseline_fill(chw, mask)
        recon = inf.predict_patch(chw, mask) if max(H, W) <= 512 else \
            _scene_predict(inf, chw, mask)

        from cloudclear.metrics.evaluate import compute_all_metrics

        m_cf = compute_all_metrics(recon, chw, only_cloud_region=True, cloud_mask=mask)
        m_bl = compute_all_metrics(baseline, chw, only_cloud_region=True, cloud_mask=mask)
        info = {
            "CloudFormer_PSNR": m_cf["PSNR"], "CloudFormer_SSIM": m_cf["SSIM"],
            "Baseline_PSNR": m_bl["PSNR"], "Baseline_SSIM": m_bl["SSIM"],
            "cloud_cover_pct": round(float(mask.mean()) * 100, 2),
        }
        return _to_display(baseline), _to_display(recon), info
    except Exception as e:  # noqa: BLE001
        log.exception("comparison failed")
        return None, None, {"error": str(e)}


def _baseline_fill(chw, mask):
    """Simple inpainting baseline: replace cloudy pixels with the global per-band
    mean of clear pixels (cv2 Telea if available)."""
    out = chw.copy()
    m = mask > 0.5
    if not np.any(m):
        return out
    try:
        import cv2

        disp = _to_display(chw)
        inpainted = cv2.inpaint(disp, (m * 255).astype(np.uint8), 3, cv2.INPAINT_TELEA)
        # map back NIR,R,G -> G,R,NIR
        nir, r, g = inpainted[..., 0] / 255.0, inpainted[..., 1] / 255.0, inpainted[..., 2] / 255.0
        return np.stack([g, r, nir], axis=0).astype(np.float32)
    except Exception:  # noqa: BLE001
        for b in range(chw.shape[0]):
            clear_mean = chw[b][~m].mean() if np.any(~m) else chw[b].mean()
            out[b][m] = clear_mean
        return out


def _resize_chw(chw, H, W):
    if chw.shape[-2:] == (H, W):
        return chw
    try:
        import cv2

        hwc = np.transpose(chw, (1, 2, 0))
        r = cv2.resize(hwc, (W, H), interpolation=cv2.INTER_LINEAR)
        return np.transpose(r, (2, 0, 1)).astype(np.float32)
    except Exception:  # noqa: BLE001
        ys = np.clip((np.arange(H) * chw.shape[-2] / H).astype(int), 0, chw.shape[-2] - 1)
        xs = np.clip((np.arange(W) * chw.shape[-1] / W).astype(int), 0, chw.shape[-1] - 1)
        return chw[:, ys][:, :, xs].astype(np.float32)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def build_demo():
    import gradio as gr

    sample = Path(__file__).resolve().parent / "assets" / "sample_images" / "sample_cloudy.png"
    examples = [[str(sample)]] if sample.exists() else None

    with gr.Blocks(title="CloudClear — LISS-IV Cloud Removal",
                   theme=gr.themes.Monochrome()) as demo:
        gr.Markdown(
            """
            # ☁️ CloudClear
            ### Generative AI Cloud Removal for LISS-IV Satellite Imagery
            *Bhartiya Antariksh Hackathon 2025 | CloudFormer (FFC-based inpainting)*
            """
        )

        with gr.Tab("🛰️ Single Image"):
            with gr.Row():
                with gr.Column():
                    cloudy_input = gr.Image(label="Cloudy Satellite Image", type="numpy")
                    mask_input = gr.Image(label="Cloud Mask (optional)", type="numpy")
                    auto_mask_cb = gr.Checkbox(label="Auto-detect cloud mask", value=True)
                    run_btn = gr.Button("Remove Clouds", variant="primary")
                    if examples:
                        gr.Examples(examples=examples, inputs=[cloudy_input])
                with gr.Column():
                    result_image = gr.Image(label="Cloud-Free Reconstruction")
                    diff_image = gr.Image(label="Difference Map")
                    metrics_output = gr.JSON(label="Quality Metrics")
            run_btn.click(process_single_image,
                          inputs=[cloudy_input, mask_input, auto_mask_cb],
                          outputs=[result_image, diff_image, metrics_output])

        with gr.Tab("📅 Multi-temporal Fusion"):
            with gr.Row():
                with gr.Column():
                    mt_cloudy = gr.Image(label="Cloudy Image", type="numpy")
                    mt_ref1 = gr.Image(label="Reference 1 (clear)", type="numpy")
                    mt_ref2 = gr.Image(label="Reference 2 (optional)", type="numpy")
                    mt_btn = gr.Button("Fuse & Reconstruct", variant="primary")
                with gr.Column():
                    mt_result = gr.Image(label="Fused Cloud-Free Result")
                    mt_metrics = gr.JSON(label="Quality Metrics")
            mt_btn.click(process_multitemporal,
                         inputs=[mt_cloudy, mt_ref1, mt_ref2],
                         outputs=[mt_result, mt_metrics])

        with gr.Tab("📊 Model Comparison"):
            with gr.Row():
                with gr.Column():
                    cmp_input = gr.Image(label="Cloudy Image", type="numpy")
                    cmp_btn = gr.Button("Compare Baseline vs CloudFormer", variant="primary")
                with gr.Column():
                    cmp_baseline = gr.Image(label="Baseline (Telea inpaint)")
                    cmp_cf = gr.Image(label="CloudFormer")
                    cmp_info = gr.JSON(label="Comparison")
            cmp_btn.click(model_comparison, inputs=[cmp_input],
                          outputs=[cmp_baseline, cmp_cf, cmp_info])

        with gr.Tab("📖 About"):
            gr.Markdown(
                """
                ## How It Works

                CloudClear uses **CloudFormer** — a modified LaMa (Large Mask
                Inpainting) architecture adapted for multispectral satellite
                imagery reconstruction.

                ### Architecture
                - **Backbone:** Fast Fourier Convolutions (FFC) for global context
                - **Input:** 3 spectral bands (Green, Red, NIR) + Cloud mask = 4 channels
                - **Training:** RICE + synthetic cloud augmentation, fine-tunable on LISS-IV
                - **Losses:** L1 + Perceptual (LPIPS) + Spectral Angle Mapper + Adversarial

                ### LISS-IV Specs
                - Satellite: ResourceSat-2/2A
                - Resolution: 5.8 m (MX mode)
                - Bands: Green (520-590 nm), Red (620-680 nm), NIR (770-860 nm)

                ### Evaluation Metrics
                | Metric | Description | Target |
                |--------|-------------|--------|
                | PSNR  | Pixel accuracy        | >30 dB |
                | SSIM  | Structural similarity | >0.85  |
                | SAM   | Spectral fidelity     | <5°    |
                | ERGAS | Global quality        | <3     |
                | SRE   | Signal/recon. error   | higher |
                """
            )
    return demo


if __name__ == "__main__":
    import os

    demo = build_demo()
    share = os.environ.get("CLOUDCLEAR_SHARE", "0") == "1"
    demo.launch(share=share, server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
