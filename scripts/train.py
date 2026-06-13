"""Train CloudFormer for cloud removal.

Generator loss = L1 + 0.1*perceptual + 0.01*adversarial + 0.5*SAM
Discriminator: multi-scale PatchGAN, hinge loss, updated every 2 G-steps.
Features: cosine LR + warmup, gradient clipping, EMA generator, AMP on CUDA,
best-by-PSNR checkpointing, wandb (optional) or local logging.

Usage:
    python scripts/train.py --config train_config.yaml --data_h5 data/processed/patches/dataset.h5
    python scripts/train.py --config train_config.yaml --data_h5 ... --resume outputs/checkpoints/latest.pt
    python scripts/train.py --config train_config.yaml --data_h5 ... --epochs 2 --no_wandb
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from cloudclear.data.dataset import CloudRemovalDataset  # noqa: E402
from cloudclear.losses.adversarial import (  # noqa: E402
    hinge_discriminator_loss,
    hinge_generator_loss,
)
from cloudclear.losses.spectral import spectral_angle_mapper_loss  # noqa: E402
from cloudclear.metrics.evaluate import compute_all_metrics  # noqa: E402
from cloudclear.models.cloudformer import (  # noqa: E402
    CloudFormerGenerator,
    count_parameters,
)
from cloudclear.models.discriminator import MultiScalePatchGANDiscriminator  # noqa: E402
from cloudclear.utils import get_logger, load_config, save_json, select_device  # noqa: E402

log = get_logger("train")


class EMA:
    """Exponential moving average of model parameters."""

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s, m in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(m, alpha=1 - self.decay)
        for s, m in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(m)

    def state_dict(self):
        return self.shadow.state_dict()


def make_lr_lambda(warmup_steps, total_steps):
    def fn(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return fn


def build_loaders(data_h5, batch_size, patch_size, num_workers):
    train_ds = CloudRemovalDataset(data_h5, split="train", augment=True, patch_size=patch_size)
    try:
        val_ds = CloudRemovalDataset(data_h5, split="val", augment=False, patch_size=patch_size)
        if len(val_ds) == 0:
            val_ds = None
    except Exception:  # noqa: BLE001
        val_ds = None

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=False,
                              pin_memory=False)
    val_loader = None
    if val_ds is not None and len(val_ds) > 0:
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                num_workers=0, pin_memory=False)
    return train_loader, val_loader


@torch.no_grad()
def evaluate(generator, val_loader, device, max_batches=20):
    if val_loader is None:
        return {"PSNR": 0.0, "SSIM": 0.0, "SAM": 0.0, "ERGAS": 0.0, "SRE": 0.0}
    generator.eval()
    agg = {"PSNR": [], "SSIM": [], "SAM": [], "ERGAS": [], "SRE": []}
    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        x = batch["cloudy"].to(device)
        target = batch["clear"].to(device)
        pred = generator(x)
        for b in range(pred.shape[0]):
            m = compute_all_metrics(pred[b], target[b])
            for k in agg:
                agg[k].append(m[k])
    return {k: float(np.mean(v)) if v else 0.0 for k, v in agg.items()}


def train_entry(config, data_h5, resume, no_wandb, epochs_override=None,
                batch_override=None, max_steps=None, num_workers=0):
    cfg = load_config(config)
    tcfg = cfg["training"]
    mcfg = cfg["model"]
    lw = tcfg["loss_weights"]

    device = select_device("auto")
    log.info("Device: %s", device)

    epochs = int(epochs_override or tcfg["epochs"])
    batch_size = int(batch_override or tcfg["batch_size"])
    patch_size = int(tcfg.get("patch_size", 256))

    train_loader, val_loader = build_loaders(data_h5, batch_size, patch_size, num_workers)
    log.info("Train batches: %d | Val batches: %s", len(train_loader),
             len(val_loader) if val_loader else "none")

    # Models
    G = CloudFormerGenerator(
        in_channels=int(mcfg["in_channels"]), out_channels=int(mcfg["out_channels"]),
        base_channels=int(mcfg["base_channels"]), depth=int(mcfg["depth"]),
        ffc_ratio=float(mcfg["ffc_ratio"]),
    ).to(device)
    D = MultiScalePatchGANDiscriminator(in_channels=int(mcfg["out_channels"])).to(device)
    log.info("Generator params: %.2fM | Discriminator params: %.2fM",
             count_parameters(G) / 1e6, count_parameters(D) / 1e6)

    # Perceptual loss (optional heavy import; degrade gracefully)
    try:
        from cloudclear.losses.perceptual import PerceptualLoss

        perceptual = PerceptualLoss().to(device)
    except Exception as e:  # noqa: BLE001
        log.warning("Perceptual loss unavailable (%s); using L1 substitute.", e)
        perceptual = None

    opt_g = torch.optim.AdamW(G.parameters(), lr=float(tcfg["lr_generator"]),
                              betas=(0.5, 0.999), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(D.parameters(), lr=float(tcfg["lr_discriminator"]),
                              betas=(0.5, 0.999), weight_decay=1e-4)

    total_steps = max(1, epochs * len(train_loader))
    warmup = int(tcfg.get("warmup_steps", 500))
    sch_g = torch.optim.lr_scheduler.LambdaLR(opt_g, make_lr_lambda(warmup, total_steps))
    sch_d = torch.optim.lr_scheduler.LambdaLR(opt_d, make_lr_lambda(warmup, total_steps))

    ema = EMA(G, decay=0.999)
    l1 = nn.L1Loss()

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    best_psnr = -1.0
    if resume and Path(resume).exists():
        start_epoch, best_psnr = load_checkpoint(resume, G, D, opt_g, opt_d, ema, device)
        log.info("Resumed from %s @ epoch %d (best PSNR %.3f)", resume, start_epoch, best_psnr)

    # wandb (optional)
    wb = None
    if not no_wandb:
        try:
            import wandb

            wb = wandb.init(project="cloudclear", config=cfg, reinit=True)
        except Exception as e:  # noqa: BLE001
            log.warning("wandb unavailable (%s); logging locally.", e)
            wb = None

    ckpt_dir = Path("outputs/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    history = []

    global_step = 0
    stop = False
    epoch = start_epoch
    for epoch in range(start_epoch, epochs):
        G.train()
        D.train()
        running = {"G": 0.0, "D": 0.0, "L1": 0.0, "SAM": 0.0, "perc": 0.0, "adv": 0.0}
        nb = 0
        for it, batch in enumerate(train_loader):
            x = batch["cloudy"].to(device)        # [B,4,H,W]
            target = batch["clear"].to(device)    # [B,3,H,W]

            # ---------------- Generator ----------------
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = G(x)
                loss_l1 = l1(pred, target)
                loss_sam = spectral_angle_mapper_loss(pred, target)
                if perceptual is not None:
                    loss_perc = perceptual(pred, target)
                else:
                    loss_perc = torch.tensor(0.0, device=device)
                disc_fake = D(pred)
                loss_adv = hinge_generator_loss(disc_fake)
                loss_g = (lw["pixel_l1"] * loss_l1
                          + lw["perceptual"] * loss_perc
                          + lw["adversarial"] * loss_adv
                          + lw["spectral_angle"] * loss_sam)
            scaler.scale(loss_g).backward()
            scaler.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            scaler.step(opt_g)
            scaler.update()
            ema.update(G)

            # ---------------- Discriminator (every 2 G-steps) -------------
            loss_d_val = 0.0
            if global_step % 2 == 0:
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    disc_real = D(target)
                    disc_fake_det = D(pred.detach())
                    loss_d = hinge_discriminator_loss(disc_real, disc_fake_det)
                scaler.scale(loss_d).backward()
                scaler.unscale_(opt_d)
                torch.nn.utils.clip_grad_norm_(D.parameters(), 1.0)
                scaler.step(opt_d)
                scaler.update()
                loss_d_val = float(loss_d.detach().cpu())

            sch_g.step()
            sch_d.step()
            global_step += 1
            nb += 1

            running["G"] += float(loss_g.detach().cpu())
            running["D"] += loss_d_val
            running["L1"] += float(loss_l1.detach().cpu())
            running["SAM"] += float(loss_sam.detach().cpu())
            running["perc"] += float(loss_perc.detach().cpu()) if torch.is_tensor(loss_perc) else 0.0
            running["adv"] += float(loss_adv.detach().cpu())

            if it % 10 == 0:
                log.info("epoch %d it %d/%d | G %.4f D %.4f | L1 %.4f SAM %.4f perc %.4f adv %.4f | lr %.2e",
                         epoch, it, len(train_loader), running["G"] / nb, running["D"] / nb,
                         running["L1"] / nb, running["SAM"] / nb, running["perc"] / nb,
                         running["adv"] / nb, sch_g.get_last_lr()[0])
            if wb:
                wb.log({f"train/{k}": v / nb for k, v in running.items()}, step=global_step)

            if max_steps and global_step >= max_steps:
                stop = True
                break

        # ---------------- Eval + checkpoint ----------------
        metrics = evaluate(ema.shadow, val_loader, device)
        log.info("[epoch %d] VAL  PSNR %.3f SSIM %.3f SAM %.3f ERGAS %.3f SRE %.3f",
                 epoch, metrics["PSNR"], metrics["SSIM"], metrics["SAM"],
                 metrics["ERGAS"], metrics["SRE"])
        if wb:
            wb.log({f"val/{k}": v for k, v in metrics.items()}, step=global_step)
        history.append({"epoch": epoch, **metrics})

        save_checkpoint(ckpt_dir / "latest.pt", G, D, opt_g, opt_d, ema, epoch + 1,
                        best_psnr, cfg)
        save_every = int(tcfg.get("save_every", 5))
        if (epoch + 1) % save_every == 0:
            save_checkpoint(ckpt_dir / f"epoch_{epoch + 1}.pt", G, D, opt_g, opt_d,
                            ema, epoch + 1, best_psnr, cfg)
        if metrics["PSNR"] >= best_psnr:
            best_psnr = metrics["PSNR"]
            save_checkpoint(ckpt_dir / "best.pt", G, D, opt_g, opt_d, ema, epoch + 1,
                            best_psnr, cfg)
            log.info("New best PSNR %.3f -> saved best.pt", best_psnr)

        if stop:
            log.info("Reached max_steps=%s; stopping early.", max_steps)
            break

    # Always ensure a best.pt exists.
    if not (ckpt_dir / "best.pt").exists():
        save_checkpoint(ckpt_dir / "best.pt", G, D, opt_g, opt_d, ema,
                        epoch + 1, best_psnr, cfg)

    save_json({"history": history, "best_psnr": best_psnr},
              "outputs/results/training_history.json")
    if wb:
        wb.finish()
    log.info("Training complete. Best val PSNR: %.3f", best_psnr)
    return best_psnr


def save_checkpoint(path, G, D, opt_g, opt_d, ema, epoch, best_psnr, cfg):
    torch.save({
        "generator": G.state_dict(),
        "discriminator": D.state_dict(),
        "ema_generator": ema.state_dict(),
        "opt_g": opt_g.state_dict(),
        "opt_d": opt_d.state_dict(),
        "epoch": epoch,
        "best_psnr": best_psnr,
        "model_config": cfg["model"],
    }, path)


def load_checkpoint(path, G, D, opt_g, opt_d, ema, device):
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except Exception:  # noqa: BLE001
        ckpt = torch.load(path, map_location=device)
    G.load_state_dict(ckpt["generator"], strict=False)
    if "discriminator" in ckpt:
        D.load_state_dict(ckpt["discriminator"], strict=False)
    if "ema_generator" in ckpt:
        ema.shadow.load_state_dict(ckpt["ema_generator"], strict=False)
    try:
        opt_g.load_state_dict(ckpt["opt_g"])
        opt_d.load_state_dict(ckpt["opt_d"])
    except Exception:  # noqa: BLE001
        pass
    return int(ckpt.get("epoch", 0)), float(ckpt.get("best_psnr", -1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data_h5", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no_wandb", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--max_steps", type=int, default=None,
                    help="Stop after N optimisation steps (for quick sanity runs).")
    ap.add_argument("--num_workers", type=int, default=0)
    args = ap.parse_args()

    train_entry(args.config, args.data_h5, args.resume, args.no_wandb,
                epochs_override=args.epochs, batch_override=args.batch_size,
                max_steps=args.max_steps, num_workers=args.num_workers)


# click-compatible alias (entry point)
def train():  # pragma: no cover
    main()


if __name__ == "__main__":
    main()
