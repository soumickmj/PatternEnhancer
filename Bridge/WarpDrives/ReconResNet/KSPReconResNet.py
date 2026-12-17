"""Complex-valued ReconResNet in k-space (ISMRM 2021, #1757).

Original: NCC1701 Bridge/WarpDrives/ReconResNet/KSPReconResNet.py, Copyright 2020 Soumick Chatterjee & OvGU:ESF:MEMoRIAL.
Changes: layer classes are passed instead of written to globals(); the forward body is ReconResNet's; the mask for
`under_replace` comes with each call; k-space is normalised per sample (`legacy_norm=True`: one maximum for the batch);
arguments without effect (`out_channels`, `is_replicatepad`) and the FFT norm (always orthonormal) are gone.
Parameter names are unchanged, so original state dicts load.
"""
from functools import partial
from types import SimpleNamespace

import torch
import torchcomplex.nn as cnn
from torch import nn

from patternenhancer.Bridge.Registry import Capability, register
from patternenhancer.Engineering.physics.fft import fftc, ifftc

from .ReconResNet import DownsamplingBlock, ReconResNet, UpsamplingBlock


def peak(x, legacy_norm=False):
    """Largest magnitude of each sample, or of the whole batch as in the original."""
    dims = tuple(range(0 if legacy_norm else 1, x.ndim))
    return x.abs().amax(dim=dims, keepdim=True).clamp_min(1e-12)


class ComplexInstanceNorm(nn.Module):
    """Instance normalisation for complex features, the layer the original left as a TODO and replaced by nothing.

    "instance": mean removed, then whitened with the 2 x 2 covariance of real and imaginary part (Trabelsi et al. 2018, per
    sample and channel instead of per batch), the complex counterpart of the real ReconResNet's InstanceNorm.
    "rms": divided by the root mean square magnitude only, so a phase common to the whole input passes through unchanged.
    No parameters, like the real one, so state dicts stay the same.
    """

    def __init__(self, mode, eps=1e-5):
        super().__init__()
        self.mode, self.eps = mode, eps

    def forward(self, x):
        dims = tuple(range(2, x.ndim))
        if self.mode == "rms":
            return x / (x.abs().square().mean(dims, keepdim=True) + self.eps).sqrt()
        x = x - x.mean(dims, keepdim=True)
        rr = x.real.square().mean(dims, keepdim=True) + self.eps
        ii = x.imag.square().mean(dims, keepdim=True) + self.eps
        ri = (x.real * x.imag).mean(dims, keepdim=True)
        s = (rr * ii - ri.square()).sqrt()  # inverse square root of [[rr, ri], [ri, ii]]
        scale = 1 / (s * (rr + ii + 2 * s).sqrt())
        return torch.complex(((ii + s) * x.real - ri * x.imag) * scale, ((rr + s) * x.imag - ri * x.real) * scale)


def _norm(kind, batchnorm, weighted):
    if batchnorm or kind == "batch":
        return weighted("BatchNorm")
    if kind not in ("none", "instance", "rms"):
        raise ValueError(f"complex_norm={kind!r} is not none, instance, rms or batch")
    return nn.Identity if kind == "none" else lambda features: ComplexInstanceNorm(kind)


def _layers(is3D, batchnorm, leaky, complex_weights, complex_norm):
    d = "3d" if is3D else "2d"

    def weighted(name):
        return partial(getattr(cnn, f"{name}{d}"), complex_weights=complex_weights)

    return SimpleNamespace(
        conv=weighted("Conv"), convtrans=weighted("ConvTranspose"), drop=getattr(cnn, f"Dropout{d}"),
        norm=_norm(complex_norm, batchnorm, weighted),
        pad=nn.Identity, act=cnn.AdaptiveCmodReLU if leaky else cnn.zReLU, interp="sinc")


class ResidualBlock(nn.Module):
    def __init__(self, L, features, drop_prob):
        super().__init__()
        self.conv_block = nn.Sequential(
            L.conv(features, features, 3, padding=1), L.norm(features), L.act(), L.drop(p=drop_prob, inplace=True),
            L.conv(features, features, 3, padding=1), L.norm(features))

    def forward(self, x):
        return x + self.conv_block(x)


def _upsampling(L, in_features, out_features, mode, post_interp_convtrans):
    block = UpsamplingBlock(L, in_features, out_features, mode, post_interp_convtrans)
    if mode != "convtrans":  # zero padding inside the convolution instead of a padding layer
        block.conv_block = nn.Sequential(L.conv(in_features, out_features, 3, padding=1), L.norm(out_features), L.act())
    return block


class KSPResNet(nn.Module):
    """The original network: k-space in; k-space (`img_out_mode=0`), complex image (1) or magnitude image (2) out.

    `under_replace` keeps the measured samples and needs the sampling mask: `net(ksp, mask)`.
    """

    def __init__(self, n_channels=1, res_blocks=14, starting_nfeatures=64, updown_blocks=0, is_relu_leaky=True,
                 do_batchnorm=False, res_drop_prob=0.2, out_act="relu", forwardV=0, upinterp_algo="sinc",
                 post_interp_convtrans=False, is3D=False, img_out_mode=0, under_replace=False, inner_norm_ksp=True,
                 complex_weights=True, legacy_norm=False, complex_norm="none"):
        super().__init__()
        L = _layers(is3D, do_batchnorm, is_relu_leaky, complex_weights, complex_norm)
        self.forwardV, self.img_out_mode, self.under_replace = forwardV, img_out_mode, under_replace
        self.inner_norm_ksp, self.legacy_norm = inner_norm_ksp, legacy_norm
        nf = starting_nfeatures
        self.intialConv = nn.Sequential(L.conv(n_channels, nf, 7, padding=3), L.norm(nf), L.act())
        widths = [nf * 2**i for i in range(updown_blocks + 1)]
        self.downsam = nn.ModuleList(DownsamplingBlock(L, a, b) for a, b in zip(widths, widths[1:]))
        self.resblocks = nn.Sequential(*(ResidualBlock(L, widths[-1], res_drop_prob) for _ in range(res_blocks)))
        self.upsam = nn.ModuleList(_upsampling(L, b, a, upinterp_algo, post_interp_convtrans)
                                   for a, b in reversed(list(zip(widths, widths[1:]))))
        head = {"sigmoid": cnn.Sigmoid, "relu": L.act, "tanh": cnn.Tanh}.get(out_act)
        self.finalconv = nn.Sequential(L.conv(nf, n_channels, 7, padding=3), *([head()] if head else []))

    _body = ReconResNet.forward

    def restore(self, ksp, mask=None):
        """k-space -> k-space."""
        if self.under_replace and mask is None:
            raise ValueError("under_replace needs the sampling mask")
        scale = peak(ksp, self.legacy_norm) if self.inner_norm_ksp else 1
        ksp = ksp / scale
        with torch.autocast(ksp.device.type, enabled=False):  # bf16 has no complex type, fp16 loses outer k-space
            out = self._body(ksp)
        if self.under_replace:
            out = ksp + (1 - mask) * out
        return out * scale

    def forward(self, ksp, mask=None):
        out = self.restore(ksp, mask)
        if self.img_out_mode == 0:
            return out
        out = ifftc(out)
        return out.abs() if self.img_out_mode == 2 else out


@register("ksp-reconresnet", Capability(modality=("mri",), task=("recon",), dim=("2d", "3d"), sampling=("cartesian",),
                                        domain=("kspace",), dtype=("complex",), coils=("single",),
                                        needs_physics=True, memory="medium"),
          paper="ISMRM 2021 #1757", model_ids={1: {}})
class KSPReconResNet(KSPResNet):
    """KSPResNet for the engine: restores the measured k-space `y` and returns the magnitude image (`img_out_mode=2`)
    or the complex one (1). Without `y` it takes the FFT of `x0`, which must then be complex to carry the phase."""

    def __init__(self, img_out_mode=2, **kwargs):
        if img_out_mode not in (1, 2):
            raise ValueError("img_out_mode must be 1 (complex image) or 2 (magnitude); for k-space out use KSPResNet")
        super().__init__(img_out_mode=img_out_mode, **kwargs)

    def forward(self, x0, y=None, physics=None):
        if y is None:
            return super().forward(fftc(x0))
        out = physics.backproject(self.restore(y, physics.mask))
        return out.abs() if self.img_out_mode == 2 else out
