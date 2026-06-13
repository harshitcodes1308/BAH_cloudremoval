# ☁️ CloudClear — Generative AI Cloud Removal for LISS-IV Imagery

*Bhartiya Antariksh Hackathon 2025 · CloudFormer (FFC-based inpainting)*

---

## 1. Problem Statement

Optical remote-sensing imagery from ISRO's **LISS-IV** sensor (ResourceSat-2/2A,
5.8 m, bands Green/Red/NIR) is frequently corrupted by cloud cover — especially
over the cloud-prone North-Eastern Region of India. Clouds and their shadows
occlude the ground, break time-series analysis, and render large fractions of
acquired scenes unusable for agriculture, forestry, flood mapping, and change
detection. Manually discarding cloudy scenes wastes expensive satellite tasking
and leaves temporal gaps.

**CloudClear** reconstructs the ground surface beneath clouds using a generative
inpainting model. Given a cloudy multispectral scene (and a cloud mask, which can
be auto-detected), it produces a plausible, spectrally-consistent cloud-free
reconstruction while preserving the radiometric and structural characteristics of
the clear regions. The pipeline is built for LISS-IV but trains on widely
available cloud-removal benchmarks (RICE, Sentinel-2) plus large-scale synthetic
cloud augmentation, so it works today and improves as real LISS-IV data is added.

---

## 2. Solution Overview

CloudClear's core is **CloudFormer**, a [LaMa](https://arxiv.org/abs/2109.07161)-style
generator built on **Fast Fourier Convolutions (FFC)**. FFCs give every layer a
global receptive field via an in-network FFT, which is exactly what large-mask
cloud removal needs — context from far outside the cloud hole.

```
                         CloudFormer Generator
  Cloudy (G,R,NIR) ┐
                   ├─[concat]→ [B,4,H,W]
  Cloud mask       ┘                │
                                    ▼
                       ReflectionPad + 7x7 Conv  (stem)
                                    │  [B, 64, H, W]
                          2× stride-2 Conv (down)
                                    │  [B, 256, H/4, W/4]
                       ┌────────────┴────────────┐
                       │   8 × FFCResNetBlock     │
                       │  local 3x3  ╎  FFT global │   ← global receptive field
                       └────────────┬────────────┘
                          2× ConvTranspose (up)
                                    │  [B, 64, H, W]
                       ReflectionPad + 7x7 Conv + Sigmoid
                                    ▼
                    Reconstruction (G,R,NIR) [B,3,H,W]
                    └─ composited: pred·mask + input·(1-mask)

  Training adversary: Multi-scale PatchGAN (1×, ½×, ¼×), hinge loss
  Losses: L1·1.0  +  Perceptual(LPIPS)·0.1  +  Adversarial·0.01  +  SAM·0.5
```

**Key design choices**
- **4-channel input** (3 spectral + mask) and **3-channel output**, sigmoid-bounded.
- **Mask compositing** in the generator keeps clear pixels untouched.
- **Spectral Angle Mapper (SAM) loss** enforces per-pixel spectral fidelity — vital
  for multispectral data, not just RGB appearance.
- **Graceful degradation:** every optional dependency (rasterio/GDAL, h5py, cv2,
  lpips, scipy, wandb) has a pure-numpy/pure-torch fallback, so the pipeline never
  hard-crashes on a missing library or a failed download.

---

## 3. Quick Start

```bash
# 0. (recommended) create an environment, then install
pip install -r requirements.txt
pip install -e .

# 1. Generate a synthetic LISS-IV-like dataset (works fully offline)
python scripts/create_synthetic_demo_data.py --n 60 --size 512

# 2. Prepare the training set (extract patches -> HDF5/NPZ)
python scripts/prepare_data.py --output_dir data/ --patch_size 256

# 3. Train (quick sanity run: 2 epochs, no wandb)
python scripts/train.py --config train_config.yaml \
    --data_h5 data/processed/patches/dataset.h5 --epochs 2 --no_wandb

# 4. Evaluate the best checkpoint
python scripts/evaluate.py --checkpoint outputs/checkpoints/best.pt \
    --test_h5 data/processed/patches/dataset.h5

# 5. Launch the demo
python demo/app.py        # http://127.0.0.1:7860
```

Run the test-suite at any time:

```bash
python -m pytest tests/ -q          # or: python tests/test_pipeline.py
```

---

## 4. Datasets

| Source | Script | Notes |
|--------|--------|-------|
| **Synthetic LISS-IV** | `scripts/create_synthetic_demo_data.py` | Vegetation/water/urban scenes, procedural clouds. Always available. |
| **RICE** | `data/download/download_rice.py` | Git/HTTP with synthetic fallback. |
| **Sentinel-2 (SEN2-MTC)** | `data/download/download_sen2.py` | Zenodo with synthetic fallback. |
| **Cloud textures** | `data/download/download_cloud_textures.py` | Procedural Perlin/elliptical mask bank. |
| **SRTM DEM** | `data/download/download_dem.py` | `elevation` package or synthetic fractal DEM. |
| **LISS-IV (real)** | *drop in* `data/raw/lissiv/` | From [Bhoonidhi](https://bhoonidhi.nrsc.gov.in). See below. |

### Adding real LISS-IV data
1. Download LISS-IV MX scenes (GeoTIFF, bands Green/Red/NIR) from Bhoonidhi.
2. (Optional) radiometrically calibrate:
   ```python
   from cloudclear.preprocessing.calibration import calibrate_lissiv_scene
   calibrate_lissiv_scene("scene.tif", "scene_toa.tif", metadata_path="BAND_META.txt")
   ```
3. Point data prep at the directory — clouds are synthesised onto real scenes for
   paired supervision:
   ```bash
   python scripts/prepare_data.py --output_dir data/ --lissiv_dir data/raw/lissiv/
   ```

---

## 5. Training

Configured via `train_config.yaml`. Highlights:
- AdamW, cosine LR with warmup, gradient clipping (1.0)
- Discriminator updated every 2 generator steps
- EMA generator weights used for evaluation/checkpoints
- AMP mixed precision on CUDA; CPU/MPS auto-detected
- Best checkpoint selected by validation PSNR → `outputs/checkpoints/best.pt`

```bash
python scripts/train.py --config train_config.yaml \
    --data_h5 data/processed/patches/dataset.h5            # full 50-epoch run
python scripts/train.py ... --resume outputs/checkpoints/latest.pt   # resume
python scripts/train.py ... --max_steps 50 --no_wandb               # CI smoke run
```

---

## 6. Evaluation & Expected Results

Metrics computed within the cloud region (`cloudclear/metrics/evaluate.py`):

| Metric | Meaning | Direction | Target |
|--------|---------|-----------|--------|
| PSNR  | Pixel accuracy (dB)    | ↑ | > 30 |
| SSIM  | Structural similarity  | ↑ | > 0.85 |
| SAM   | Spectral angle (°)     | ↓ | < 5 |
| ERGAS | Global relative error  | ↓ | < 3 |
| SRE   | Signal/recon. error    | ↑ | higher |

> Numbers depend heavily on training length and data. On synthetic data a short
> run already produces strong PSNR/SSIM; real LISS-IV fine-tuning is expected to
> reach the targets above. `scripts/evaluate.py` writes a CloudFormer-vs-baseline
> comparison so improvement over "no removal" is always quantified.

---

## 7. Results Showcase

After `scripts/evaluate.py`, look in:
- `outputs/figures/sample_*.png` — Cloudy │ Reconstruction │ Ground truth │ |error|
- `outputs/figures/metrics_comparison.png` — bar chart vs baseline
- `outputs/figures/ndvi_note.png` — per-sample PSNR distribution
- `outputs/results/test_metrics.csv` — per-sample metrics
- `outputs/results/test_summary.json` — aggregate + ablation
- `outputs/results/ablation_table.csv` — method comparison table

Interactive exploration: `notebooks/01_data_exploration.ipynb` and
`notebooks/04_results_visualization.ipynb`.

---

## 8. Inference on Full Scenes

```python
from cloudclear.inference.infer import CloudClearInference
inf = CloudClearInference("outputs/checkpoints/best.pt", device="auto")
inf.predict_scene("data/raw/lissiv/scene.tif", "outputs/results/scene_clear.tif")
```
Large scenes are tiled with overlap and blended with a Gaussian window for
seam-free reconstruction; CRS/transform/nodata are preserved.

---

## 9. Project Layout

```
cloudclear/        core library (models, data, losses, metrics, preprocessing, inference)
data/download/     dataset downloaders (with offline fallbacks)
scripts/           create_synthetic_demo_data, prepare_data, train, evaluate, smoke_test
demo/app.py        Gradio 4 app (4 tabs)
notebooks/         data exploration + results visualization
tests/             pytest end-to-end pipeline tests
outputs/           checkpoints, results, figures
```

---

## 10. Docker

```bash
docker compose up --build        # builds image, serves demo on :7860
```

---

## 11. Hackathon Context

Built for the **Bhartiya Antariksh Hackathon 2025**, problem statement on cloud
removal / reconstruction in LISS-IV imagery. CloudClear demonstrates an
end-to-end, reproducible, dependency-resilient pipeline: data → preprocessing →
FFC-based generative model → evaluation → interactive demo.

*CloudClear v1.0 — MIT License.*
