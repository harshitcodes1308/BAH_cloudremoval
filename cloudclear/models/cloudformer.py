"""CloudFormer: Fast Fourier Convolution (FFC) based cloud-removal generator.

Based on LaMa (Suvorov et al., 2022, "Resolution-robust Large Mask Inpainting
with Fourier Convolutions") adapted for 3-band multispectral satellite imagery.

Differences from the original LaMa:
  1. in_channels = 4  (Green, Red, NIR + cloud mask)
  2. out_channels = 3 (reconstructed Green, Red, NIR)
  3. Designed to pair with a Spectral Angle Mapper loss (see losses/spectral.py)
  4. No ImageNet-VGG dependency baked into the model; perceptual loss is external.

Architecture (encoder-bottleneck-decoder, LaMa-style):
  Input [B,4,H,W]
    -> reflect-pad + 7x7 conv stem        -> [B, base, H, W]
    -> 2x downsample convs                 -> [B, 4*base, H/4, W/4]
    -> depth x FFCResNetBlock              (local 3x3 + global FFT branch)
    -> 2x upsample (transpose) convs       -> [B, base, H, W]
    -> reflect-pad + 7x7 conv head + sigmoid -> [B,3,H,W]
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Fourier branch
# ---------------------------------------------------------------------------
class FourierUnit(nn.Module):
    """Global context via a real 2D FFT, a 1x1 conv on the concatenated
    real/imag spectrum, and an inverse FFT.
    """

    def __init__(self, in_channels: int, out_channels: int, groups: int = 1):
        super().__init__()
        self.groups = groups
        # operate on concatenated [real, imag] -> 2x channels
        self.conv = nn.Conv2d(in_channels * 2, out_channels * 2, kernel_size=1,
                              stride=1, padding=0, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels * 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # rfft2 over spatial dims -> complex [B, C, H, W//2+1]
        ffted = torch.fft.rfft2(x, dim=(-2, -1), norm="ortho")
        real = ffted.real
        imag = ffted.imag
        # stack real/imag along channel dim
        x_cat = torch.cat([real, imag], dim=1)  # [B, 2C, H, W//2+1]
        x_cat = self.relu(self.bn(self.conv(x_cat)))
        # split back
        out_c = x_cat.shape[1] // 2
        real2 = x_cat[:, :out_c]
        imag2 = x_cat[:, out_c:]
        ffted_out = torch.complex(real2, imag2)
        out = torch.fft.irfft2(ffted_out, s=(H, W), dim=(-2, -1), norm="ortho")
        return out


class SpectralTransform(nn.Module):
    """Spectral transform used by the global branch of an FFC layer.

    A 1x1 conv reduces channels, a FourierUnit captures global context, and a
    residual 1x1 conv projects back. An optional Local Fourier Unit (LFU)
    aggregates context from spatial sub-blocks.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 groups: int = 1, enable_lfu: bool = True):
        super().__init__()
        self.enable_lfu = enable_lfu
        self.stride = stride
        if stride == 2:
            self.downsample = nn.AvgPool2d(kernel_size=2, stride=2)
        else:
            self.downsample = nn.Identity()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, kernel_size=1, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(inplace=True),
        )
        self.fu = FourierUnit(out_channels // 2, out_channels // 2, groups)
        if enable_lfu:
            self.lfu = FourierUnit(out_channels // 2, out_channels // 2, groups)
        self.conv2 = nn.Conv2d(out_channels // 2, out_channels, kernel_size=1,
                               groups=groups, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.downsample(x)
        x = self.conv1(x)
        output = self.fu(x)

        xs = 0
        # LFU (canonical LaMa): tile channels into 2x2 spatial sub-blocks, run a
        # shared FourierUnit, then broadcast back. Requires even, >=2 spatial dims
        # and C divisible by 4; otherwise skipped safely.
        if self.enable_lfu:
            n, c, h, w = x.shape
            split_no = 2
            if (h >= split_no and w >= split_no and h % split_no == 0
                    and w % split_no == 0 and c % 4 == 0):
                split_h = h // split_no
                split_w = w // split_no
                xs = torch.cat(torch.split(x[:, : c // 4], split_h, dim=-2), dim=1).contiguous()
                xs = torch.cat(torch.split(xs, split_w, dim=-1), dim=1).contiguous()
                xs = self.lfu(xs)
                xs = xs.repeat(1, 1, split_no, split_no).contiguous()
                if xs.shape[-2:] != output.shape[-2:]:
                    xs = F.interpolate(xs, size=output.shape[-2:], mode="nearest")
        return self.conv2(x + output + xs)


# ---------------------------------------------------------------------------
# Fast Fourier Convolution
# ---------------------------------------------------------------------------
class FFC(nn.Module):
    """Fast Fourier Convolution: splits channels into a local branch (ordinary
    convolution) and a global branch (SpectralTransform), with cross-branch
    information exchange.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 ratio_gin: float = 0.75, ratio_gout: float = 0.75, stride: int = 1,
                 padding: int = 1, groups: int = 1, enable_lfu: bool = True):
        super().__init__()
        self.ratio_gin = ratio_gin
        self.ratio_gout = ratio_gout

        in_cg = int(in_channels * ratio_gin)
        in_cl = in_channels - in_cg
        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg
        self.in_cl, self.in_cg = in_cl, in_cg
        self.out_cl, self.out_cg = out_cl, out_cg

        def maybe_conv(ci, co, **kw):
            if ci == 0 or co == 0:
                return None
            return nn.Conv2d(ci, co, **kw)

        self.convl2l = maybe_conv(in_cl, out_cl, kernel_size=kernel_size, stride=stride,
                                  padding=padding, groups=groups, bias=False)
        self.convl2g = maybe_conv(in_cl, out_cg, kernel_size=kernel_size, stride=stride,
                                  padding=padding, groups=groups, bias=False)
        self.convg2l = maybe_conv(in_cg, out_cl, kernel_size=kernel_size, stride=stride,
                                  padding=padding, groups=groups, bias=False)
        self.convg2g = (
            SpectralTransform(in_cg, out_cg, stride=stride, groups=groups,
                              enable_lfu=enable_lfu)
            if in_cg > 0 and out_cg > 0 else None
        )

    def forward(self, x):
        # x is a tuple (x_local, x_global)
        x_l, x_g = x if isinstance(x, tuple) else (x, 0)

        out_l = 0
        out_g = 0
        if self.convl2l is not None and torch.is_tensor(x_l):
            out_l = out_l + self.convl2l(x_l)
        if self.convg2l is not None and torch.is_tensor(x_g):
            out_l = out_l + self.convg2l(x_g)
        if self.convl2g is not None and torch.is_tensor(x_l):
            out_g = out_g + self.convl2g(x_l)
        if self.convg2g is not None and torch.is_tensor(x_g):
            out_g = out_g + self.convg2g(x_g)
        return out_l, out_g


class FFCBNAct(nn.Module):
    """FFC + BatchNorm + activation on both branches."""

    def __init__(self, in_channels, out_channels, kernel_size=3, ratio_gin=0.75,
                 ratio_gout=0.75, stride=1, padding=1, activation=nn.ReLU,
                 enable_lfu=True):
        super().__init__()
        self.ffc = FFC(in_channels, out_channels, kernel_size, ratio_gin, ratio_gout,
                       stride, padding, enable_lfu=enable_lfu)
        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg
        self.bn_l = nn.BatchNorm2d(out_cl) if out_cl > 0 else nn.Identity()
        self.bn_g = nn.BatchNorm2d(out_cg) if out_cg > 0 else nn.Identity()
        self.act_l = activation(inplace=True) if out_cl > 0 else nn.Identity()
        self.act_g = activation(inplace=True) if out_cg > 0 else nn.Identity()

    def forward(self, x):
        x_l, x_g = self.ffc(x)
        x_l = self.act_l(self.bn_l(x_l)) if torch.is_tensor(x_l) else x_l
        x_g = self.act_g(self.bn_g(x_g)) if torch.is_tensor(x_g) else x_g
        return x_l, x_g


class FFCResNetBlock(nn.Module):
    """Residual block with two FFC layers, operating on the full channel width.

    The block keeps the (local, global) channel split internally and adds a
    residual connection on each branch.
    """

    def __init__(self, dim: int, ratio_gin: float = 0.75, ratio_gout: float = 0.75,
                 enable_lfu: bool = True):
        super().__init__()
        self.conv1 = FFCBNAct(dim, dim, kernel_size=3, ratio_gin=ratio_gin,
                              ratio_gout=ratio_gout, padding=1, enable_lfu=enable_lfu)
        self.conv2 = FFCBNAct(dim, dim, kernel_size=3, ratio_gin=ratio_gin,
                              ratio_gout=ratio_gout, padding=1, enable_lfu=enable_lfu)

    def forward(self, x):
        x_l, x_g = x if isinstance(x, tuple) else (x, 0)
        id_l, id_g = x_l, x_g
        out = self.conv1((x_l, x_g))
        out = self.conv2(out)
        out_l, out_g = out
        if torch.is_tensor(id_l) and torch.is_tensor(out_l):
            out_l = out_l + id_l
        if torch.is_tensor(id_g) and torch.is_tensor(out_g):
            out_g = out_g + id_g
        return out_l, out_g


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------
class CloudFormerGenerator(nn.Module):
    """Full FFC-based cloud-removal generator.

    Args:
        in_channels:  4 (3 spectral bands + cloud mask)
        out_channels: 3 (reconstructed spectral bands)
        base_channels: feature width after the stem (64)
        depth: number of FFCResNetBlocks in the bottleneck (8)
        ffc_ratio: fraction of bottleneck channels routed to the global FFT branch
    """

    def __init__(self, in_channels: int = 4, out_channels: int = 3,
                 base_channels: int = 64, depth: int = 8, ffc_ratio: float = 0.75,
                 enable_lfu: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        ngf = base_channels

        # --- Stem (no global branch yet: ratio_gin=0) ---
        self.stem = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, ngf, kernel_size=7, padding=0, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(inplace=True),
        )

        # --- Downsampling (plain convs) ---
        self.down1 = nn.Sequential(
            nn.Conv2d(ngf, ngf * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 2), nn.ReLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(ngf * 2, ngf * 4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 4), nn.ReLU(inplace=True),
        )

        bottleneck_dim = ngf * 4
        # Entry FFC: split the all-local bottleneck features into local+global
        self.to_ffc = FFCBNAct(bottleneck_dim, bottleneck_dim, kernel_size=3, padding=1,
                               ratio_gin=0.0, ratio_gout=ffc_ratio, enable_lfu=enable_lfu)

        self.blocks = nn.ModuleList([
            FFCResNetBlock(bottleneck_dim, ratio_gin=ffc_ratio, ratio_gout=ffc_ratio,
                           enable_lfu=enable_lfu)
            for _ in range(depth)
        ])

        # Merge global branch back to a single local tensor
        self.from_ffc = FFCBNAct(bottleneck_dim, bottleneck_dim, kernel_size=3, padding=1,
                                 ratio_gin=ffc_ratio, ratio_gout=0.0, enable_lfu=enable_lfu)

        # --- Upsampling (transpose convs) ---
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=3, stride=2, padding=1,
                               output_padding=1, bias=False),
            nn.BatchNorm2d(ngf * 2), nn.ReLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=3, stride=2, padding=1,
                               output_padding=1, bias=False),
            nn.BatchNorm2d(ngf), nn.ReLU(inplace=True),
        )

        # --- Head ---
        self.head = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, out_channels, kernel_size=7, padding=0),
            nn.Sigmoid(),
        )

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(m.weight, a=0, mode="fan_in", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, in_channels, H, W] (image + mask). Returns [B, out_channels, H, W].

        When the input mask channel is provided, the model composites its
        prediction only inside the cloudy region and keeps original pixels
        elsewhere (standard inpainting behaviour), improving fidelity in clear
        areas.
        """
        inp = x
        feat = self.stem(x)
        feat = self.down1(feat)
        feat = self.down2(feat)

        x_l, x_g = self.to_ffc(feat)
        for blk in self.blocks:
            x_l, x_g = blk((x_l, x_g))
        merged, _ = self.from_ffc((x_l, x_g))

        up = self.up1(merged)
        up = self.up2(up)
        out = self.head(up)

        # Composite using the mask channel (last input channel) if shapes match.
        if inp.shape[1] == self.out_channels + 1:
            mask = inp[:, self.out_channels:self.out_channels + 1]
            rgb_in = inp[:, : self.out_channels]
            out = out * mask + rgb_in * (1.0 - mask)
        return out


def build_generator_from_config(cfg: dict) -> "CloudFormerGenerator":
    m = cfg.get("model", cfg)
    return CloudFormerGenerator(
        in_channels=int(m.get("in_channels", 4)),
        out_channels=int(m.get("out_channels", 3)),
        base_channels=int(m.get("base_channels", 64)),
        depth=int(m.get("depth", 8)),
        ffc_ratio=float(m.get("ffc_ratio", 0.75)),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
