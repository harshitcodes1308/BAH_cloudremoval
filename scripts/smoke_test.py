"""Smoke test: import all modules and run a tiny forward/backward pass.
Run: python scripts/smoke_test.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from cloudclear.utils import HAS_TORCH, load_config
from cloudclear.data.cloud_masks import (
    generate_perlin_cloud_mask, generate_elliptical_cloud_mask,
    apply_cloud_to_image, generate_cloud_shadow_mask,
)
from cloudclear.metrics.evaluate import compute_all_metrics
from cloudclear.preprocessing.patchify import extract_patches, reconstruct_from_patches
from cloudclear.preprocessing.calibration import calibration_report

print("[smoke] config:", load_config("train_config.yaml")["model"]["name"])

# cloud masks
m = generate_perlin_cloud_mask(128, 128, density=0.4)
assert m.shape == (128, 128), m.shape
print("[smoke] perlin mask mean cover=%.3f" % m.mean())
e = generate_elliptical_cloud_mask(128, 128, n_clouds=4)
print("[smoke] elliptical mask cover=%.3f" % e.mean())
img = np.random.rand(128, 128, 3).astype("float32")
cloudy, mask = apply_cloud_to_image(img, m)
assert cloudy.shape == img.shape
sh = generate_cloud_shadow_mask(m)
print("[smoke] apply_cloud ok, shadow max=%.3f" % sh.max())

# patchify
arr = np.random.rand(3, 300, 300).astype("float32")
mk = (np.random.rand(1, 300, 300) > 0.6).astype("float32")
patches = extract_patches(arr, mk, patch_size=128, overlap=16,
                          min_cloud_pct=0.0, max_cloud_pct=1.0, target_array=arr)
print("[smoke] extracted %d patches" % len(patches))
recon = reconstruct_from_patches([p[0] for p in patches], (3, 300, 300),
                                 patch_size=128, overlap=16)
print("[smoke] reconstruct shape", recon.shape)

# metrics
mm = compute_all_metrics(arr, arr)
print("[smoke] metrics(identical):", mm)
assert mm["PSNR"] > 50

print("[smoke] calibration coeffs:", list(calibration_report().keys()))

if HAS_TORCH:
    import torch
    from cloudclear.models.cloudformer import CloudFormerGenerator, count_parameters
    from cloudclear.models.discriminator import MultiScalePatchGANDiscriminator
    from cloudclear.losses.spectral import spectral_angle_mapper_loss
    from cloudclear.losses.adversarial import hinge_generator_loss, hinge_discriminator_loss

    G = CloudFormerGenerator(depth=2, base_channels=16)
    print("[smoke] generator params: %.3fM" % (count_parameters(G) / 1e6))
    x = torch.rand(1, 4, 64, 64)
    y = G(x)
    print("[smoke] G forward:", tuple(y.shape))
    assert y.shape == (1, 3, 64, 64)

    D = MultiScalePatchGANDiscriminator()
    outs = D(y)
    print("[smoke] D scales:", [tuple(o.shape) for o in outs])

    tgt = torch.rand(1, 3, 64, 64)
    loss = (torch.nn.functional.l1_loss(y, tgt)
            + 0.5 * spectral_angle_mapper_loss(y, tgt)
            + 0.01 * hinge_generator_loss(outs))
    loss.backward()
    print("[smoke] backward ok, loss=%.4f" % float(loss))

    dl = hinge_discriminator_loss(D(tgt), D(y.detach()))
    print("[smoke] disc loss=%.4f" % float(dl))
else:
    print("[smoke] torch not available; skipped model test")

print("[smoke] ALL PASSED")
