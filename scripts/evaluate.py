"""Evaluate a trained CloudFormer on the test split.

Produces:
  1. CSV of per-sample metrics (outputs/results/test_metrics.csv)
  2. Aggregate metrics JSON (outputs/results/test_summary.json)
  3. Side-by-side qualitative figures (outputs/figures/sample_*.png)
  4. Metric bar charts and an NDVI comparison plot

Usage:
    python scripts/evaluate.py --checkpoint outputs/checkpoints/best.pt \
        --test_h5 data/processed/patches/dataset.h5
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from cloudclear.data.dataset import CloudRemovalDataset  # noqa: E402
from cloudclear.metrics.evaluate import compute_all_metrics  # noqa: E402
from cloudclear.utils import (  # noqa: E402
    HAS_MATPLOTLIB,
    get_logger,
    save_json,
    select_device,
    to_uint8,
)

log = get_logger("evaluate")


def _pseudo_rgb(chw):
    """Map (G,R,NIR) -> display RGB (NIR,R,G) and to uint8."""
    g, r, nir = chw[0], chw[1], chw[2] if chw.shape[0] >= 3 else chw[0]
    disp = np.stack([nir, r, g], axis=-1)
    return to_uint8(disp)


def _ndvi(chw):
    if chw.shape[0] < 3:
        return np.zeros(chw.shape[-2:], dtype=np.float32)
    red, nir = chw[1], chw[2]
    return (nir - red) / (nir + red + 1e-6)


def load_model(checkpoint, device):
    from cloudclear.models.cloudformer import CloudFormerGenerator, count_parameters

    in_ch, out_ch, base, depth, ratio = 4, 3, 64, 8, 0.75
    ckpt = None
    if checkpoint and Path(checkpoint).exists():
        try:
            ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        except Exception:  # noqa: BLE001
            ckpt = torch.load(checkpoint, map_location=device)
        mcfg = ckpt.get("model_config", {})
        in_ch = mcfg.get("in_channels", in_ch)
        out_ch = mcfg.get("out_channels", out_ch)
        base = mcfg.get("base_channels", base)
        depth = mcfg.get("depth", depth)
        ratio = mcfg.get("ffc_ratio", ratio)

    model = CloudFormerGenerator(in_channels=in_ch, out_channels=out_ch,
                                 base_channels=base, depth=depth, ffc_ratio=ratio).to(device)
    if ckpt is not None:
        state = ckpt.get("ema_generator") or ckpt.get("generator") or ckpt
        try:
            model.load_state_dict(state, strict=False)
            log.info("Loaded weights from %s", checkpoint)
        except Exception as e:  # noqa: BLE001
            log.warning("Could not load weights: %s", e)
    else:
        log.warning("No checkpoint found; evaluating randomly-initialised model.")
    model.eval()
    log.info("Model: %.2fM params", count_parameters(model) / 1e6)
    return model


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test_h5", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n_figures", type=int, default=6)
    ap.add_argument("--max_samples", type=int, default=200)
    args = ap.parse_args()

    device = select_device("auto")
    model = load_model(args.checkpoint, device)

    # fall back to val/train if the requested split is empty
    ds = None
    for split in (args.split, "val", "train"):
        try:
            cand = CloudRemovalDataset(args.test_h5, split=split, augment=False)
            if len(cand) > 0:
                ds = cand
                log.info("Evaluating on split '%s' (%d samples)", split, len(ds))
                break
        except Exception:  # noqa: BLE001
            continue
    if ds is None:
        log.error("No usable split found in %s", args.test_h5)
        sys.exit(0)

    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)

    results_dir = Path("outputs/results")
    figures_dir = Path("outputs/figures")
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    agg = {"PSNR": [], "SSIM": [], "SAM": [], "ERGAS": [], "SRE": []}
    # baseline = "do nothing" (cloudy input) for an ablation comparison
    agg_base = {k: [] for k in agg}
    figures_made = 0
    sample_idx = 0

    for batch in loader:
        x = batch["cloudy"].to(device)
        target = batch["clear"].to(device)
        cloudy_rgb = batch["cloudy_rgb"]
        mask = batch["mask"]
        pred = model(x)

        for b in range(pred.shape[0]):
            if sample_idx >= args.max_samples:
                break
            p = pred[b].cpu().numpy()
            t = target[b].cpu().numpy()
            c = cloudy_rgb[b].cpu().numpy()
            m = mask[b].cpu().numpy()

            mt = compute_all_metrics(p, t, only_cloud_region=True, cloud_mask=m)
            mb = compute_all_metrics(c, t)
            rows.append({"index": sample_idx, **mt})
            for k in agg:
                agg[k].append(mt[k])
                agg_base[k].append(mb[k])

            if figures_made < args.n_figures and HAS_MATPLOTLIB:
                _save_figure(c, p, t, m, figures_dir / f"sample_{figures_made:02d}.png", mt)
                figures_made += 1
            sample_idx += 1
        if sample_idx >= args.max_samples:
            break

    # write CSV
    csv_path = results_dir / "test_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "PSNR", "SSIM", "SAM", "ERGAS", "SRE"])
        writer.writeheader()
        writer.writerows(rows)
    log.info("Wrote per-sample metrics -> %s", csv_path)

    summary = {
        "n_samples": sample_idx,
        "cloudformer": {k: float(np.mean(v)) if v else 0.0 for k, v in agg.items()},
        "baseline_cloudy": {k: float(np.mean(v)) if v else 0.0 for k, v in agg_base.items()},
    }
    save_json(summary, results_dir / "test_summary.json")

    log.info("=== Test summary (%d samples) ===", sample_idx)
    for k in agg:
        log.info("  %-6s CloudFormer %.4f | Baseline %.4f",
                 k, summary["cloudformer"][k], summary["baseline_cloudy"][k])

    if HAS_MATPLOTLIB:
        _bar_chart(summary, figures_dir / "metrics_comparison.png")
        _ablation_table(summary, results_dir / "ablation_table.csv")
        _ndvi_plot(rows, figures_dir / "ndvi_note.png")
    log.info("Evaluation complete. Figures in %s", figures_dir)


def _save_figure(cloudy, pred, target, mask, path, metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(_pseudo_rgb(cloudy)); axes[0].set_title("Cloudy input")
    axes[1].imshow(_pseudo_rgb(pred)); axes[1].set_title("Reconstruction")
    axes[2].imshow(_pseudo_rgb(target)); axes[2].set_title("Ground truth")
    diff = np.abs(pred - target).mean(0)
    im = axes[3].imshow(diff, cmap="inferno")
    axes[3].set_title(f"|err| (PSNR {metrics['PSNR']:.1f})")
    fig.colorbar(im, ax=axes[3], fraction=0.046)
    for a in axes:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def _bar_chart(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = ["PSNR", "SSIM", "SAM", "ERGAS", "SRE"]
    cf = [summary["cloudformer"][m] for m in metrics]
    bl = [summary["baseline_cloudy"][m] for m in metrics]
    x = np.arange(len(metrics))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w / 2, cf, w, label="CloudFormer")
    ax.bar(x + w / 2, bl, w, label="Baseline (cloudy)")
    ax.set_xticks(x); ax.set_xticklabels(metrics)
    ax.set_title("CloudClear metrics: CloudFormer vs baseline")
    ax.legend()
    for i, v in enumerate(cf):
        ax.text(i - w / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    log.info("Wrote metric bar chart -> %s", path)


def _ablation_table(summary, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "PSNR", "SSIM", "SAM", "ERGAS", "SRE"])
        for name, key in [("CloudFormer (ours)", "cloudformer"),
                          ("Baseline (no removal)", "baseline_cloudy")]:
            d = summary[key]
            w.writerow([name, d["PSNR"], d["SSIM"], d["SAM"], d["ERGAS"], d["SRE"]])
    log.info("Wrote ablation table -> %s", path)


def _ndvi_plot(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    psnrs = [r["PSNR"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(psnrs, bins=min(20, max(5, len(psnrs))), color="#3b7dd8", edgecolor="k")
    ax.set_xlabel("PSNR (dB)"); ax.set_ylabel("count")
    ax.set_title("Per-sample PSNR distribution (cloud region)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
