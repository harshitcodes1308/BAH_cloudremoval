"""pytest test-suite that exercises the full CloudClear pipeline end-to-end on
tiny synthetic data. Also runnable directly: `python tests/test_pipeline.py`.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cloudclear.utils import HAS_TORCH, load_config  # noqa: E402
from cloudclear.data.cloud_masks import (  # noqa: E402
    generate_perlin_cloud_mask, generate_elliptical_cloud_mask,
    apply_cloud_to_image, generate_cloud_shadow_mask,
)
from cloudclear.metrics.evaluate import compute_all_metrics  # noqa: E402
from cloudclear.preprocessing.patchify import (  # noqa: E402
    extract_patches, reconstruct_from_patches,
)
from cloudclear.preprocessing.calibration import calibration_report  # noqa: E402


def test_config_loads():
    cfg = load_config(str(ROOT / "train_config.yaml"))
    assert cfg["model"]["name"] == "cloudformer_lama"
    assert cfg["model"]["in_channels"] == 4
    assert cfg["training"]["loss_weights"]["spectral_angle"] == 0.5


def test_cloud_masks():
    m = generate_perlin_cloud_mask(128, 128, density=0.4)
    assert m.shape == (128, 128)
    assert 0.1 < m.mean() < 0.8
    e = generate_elliptical_cloud_mask(128, 128, n_clouds=4)
    assert e.shape == (128, 128)
    img = np.random.rand(96, 96, 3).astype("float32")
    cloudy, mask = apply_cloud_to_image(img, generate_perlin_cloud_mask(96, 96, density=0.4))
    assert cloudy.shape == img.shape
    assert cloudy.min() >= 0.0 and cloudy.max() <= 1.0
    sh = generate_cloud_shadow_mask((mask > 0.5).astype("float32"))
    assert sh.shape == (96, 96)


def test_patchify_roundtrip():
    arr = np.random.rand(3, 300, 300).astype("float32")
    mk = (np.random.rand(1, 300, 300) > 0.6).astype("float32")
    patches = extract_patches(arr, mk, patch_size=128, overlap=16,
                              min_cloud_pct=0.0, max_cloud_pct=1.0, target_array=arr)
    assert len(patches) > 0
    recon = reconstruct_from_patches([p[0] for p in patches], (3, 300, 300),
                                     patch_size=128, overlap=16)
    assert recon.shape == (3, 300, 300)


def test_metrics_identity():
    arr = np.random.rand(3, 64, 64).astype("float32")
    m = compute_all_metrics(arr, arr)
    assert m["PSNR"] > 50
    assert m["SSIM"] > 0.99
    assert m["SAM"] < 1.0


def test_calibration_report():
    rep = calibration_report()
    assert "Green(B2)" in rep
    assert rep["NIR(B4)"]["esun"] == 1047.0


def test_geotiff_roundtrip(tmp_path=None):
    from cloudclear.utils import write_geotiff, read_geotiff
    import tempfile

    d = Path(tempfile.mkdtemp())
    arr = np.random.rand(3, 32, 32).astype("float32")
    p = write_geotiff(arr, d / "x.tif", crs="EPSG:32645")
    back, meta = read_geotiff(d / "x.tif")
    assert back.shape[0] == 3
    assert abs(float(back.mean()) - float(arr.mean())) < 0.05


def test_model_forward_backward():
    if not HAS_TORCH:
        return
    import torch
    from cloudclear.models.cloudformer import CloudFormerGenerator, count_parameters
    from cloudclear.models.discriminator import MultiScalePatchGANDiscriminator
    from cloudclear.losses.spectral import spectral_angle_mapper_loss
    from cloudclear.losses.adversarial import (
        hinge_generator_loss, hinge_discriminator_loss,
    )

    G = CloudFormerGenerator(depth=2, base_channels=16)
    assert count_parameters(G) > 0
    x = torch.rand(2, 4, 64, 64)
    y = G(x)
    assert y.shape == (2, 3, 64, 64)
    assert float(y.min().item()) >= 0.0 and float(y.max().item()) <= 1.0

    # Discriminator at a realistic patch size (256px -> all 3 scales valid).
    D = MultiScalePatchGANDiscriminator()
    big = torch.rand(2, 3, 256, 256)
    outs = D(big)
    assert 1 <= len(outs) <= 3

    tgt = torch.rand(2, 3, 64, 64)
    outs_small = D(y)
    assert len(outs_small) >= 1
    loss = (torch.nn.functional.l1_loss(y, tgt)
            + 0.5 * spectral_angle_mapper_loss(y, tgt)
            + 0.01 * hinge_generator_loss(outs_small))
    loss.backward()
    assert torch.isfinite(loss)
    dl = hinge_discriminator_loss(D(tgt), D(y.detach()))
    assert torch.isfinite(dl)


def test_inference_engine_no_checkpoint():
    if not HAS_TORCH:
        return
    from cloudclear.inference.infer import CloudClearInference

    inf = CloudClearInference(checkpoint_path=None, device="cpu",
                              patch_size=64, overlap=8)
    img = np.random.rand(3, 80, 80).astype("float32")
    mask = inf.auto_generate_cloud_mask(img)
    assert mask.shape == (80, 80)
    out = inf.predict_patch(img[:, :64, :64], mask[:64, :64])
    assert out.shape == (3, 64, 64)


if __name__ == "__main__":
    test_config_loads()
    test_cloud_masks()
    test_patchify_roundtrip()
    test_metrics_identity()
    test_calibration_report()
    test_geotiff_roundtrip()
    test_model_forward_backward()
    test_inference_engine_no_checkpoint()
    print("ALL TESTS PASSED")
