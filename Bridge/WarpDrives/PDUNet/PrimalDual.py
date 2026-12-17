"""Learned primal-dual networks: PD-Net, PD-UNet, Fourier-PDNet and Fourier-PDUNet, 2D and 3D.

Original: pd-unet models/primal_dual.py (branches ct and mri), MIT, Copyright (c) 2022 phernst; pd-unet-conebeam
models/primal_dual.py; NCC1701 Bridge/WarpDrives/PDUNet/{pd,pd2,pd_crelu,pd_crelu_largekern}.py, Copyright Soumick
Chatterjee.
Changes: one class for the eight copies; the operator is an argument of `forward` and no longer part of the network;
channels are averaged before a linear operator is applied, not after it (same result, one projection per iteration,
not four or five); "magmax" is taken per sample, not over the batch; blank measurements do not give NaN.
Not ported: `PrimalDualNetworkSino` (the same network followed by a projection onto all angles) and `output_stages`
(no original training script used it). Parameter names are unchanged, so original state dicts load with strict=True.
"""
from contextlib import contextmanager, nullcontext
from functools import partial

import torch
import torch.nn.functional as F
import torchcomplex.nn as cnn
from torch import nn
from torch.utils.checkpoint import checkpoint

from patternenhancer.Bridge.Registry import Capability, register

from .UNet import UNet

FEATURES = 32


class PadConv(nn.Module):
    """Convolution that keeps the size: the axis `circular` (negative index) wraps around, the others replicate."""

    def __init__(self, conv, in_channels, out_channels, kernel_size, circular=None):
        super().__init__()
        self.conv = conv(in_channels, out_channels, kernel_size)
        nn.init.zeros_(self.conv.bias)
        dim, p = len(self.conv.kernel_size), kernel_size // 2
        axes = [-1 - i // 2 for i in range(2 * dim)]  # F.pad starts at the last axis
        self.wrap = [p * (a == circular) for a in axes] if circular else None
        self.edge = [p * (a != circular) for a in axes]

    def forward(self, x):
        if self.wrap:
            x = F.pad(x, self.wrap, mode="circular")
        return self.conv(F.pad(x, self.edge, mode="replicate"))


class Block(nn.Module):
    """x + w * layers(x, others), with one learned weight per channel of x."""

    def __init__(self, layers, weight, residual):
        super().__init__()
        self.layers = layers
        self.diff_weight = nn.Parameter(weight)
        self.residual = residual

    def forward(self, x, *others):
        device = x.device.type
        # torch has no half precision for most complex operations
        mixed = torch.is_autocast_enabled(device) and not self.diff_weight.is_complex()
        with torch.autocast(device, enabled=mixed):
            out = self.diff_weight * self.layers(torch.cat([x, *others], 1))
        return x + out if self.residual else out


class PrimalDualNetwork(nn.Module):
    """net(x0, y=y, physics=physics) with one-channel x0 and y; their grids may differ in size (super-resolution).

    Uses only `physics.transform` (or `A`, see `masked`) and `physics.backproject`.

    Args:
        n_primary, n_dual: channels kept between iterations in image and measurement space.
        primal: "conv" (three convolutions, PD-Net) or "unet" (PD-UNet; image sizes of at least 8).
        init: first image, "zeros" or "x0".
        dim: 2 or 3.
        complex_primal, complex_dual: complex layers. `complex_dual` must fit the measurements. With a real primal, the
            magnitude of a complex back-projection is taken; operators for signed images (HU) return a real one.
        complex_activation: "cmodrelu" or "crelu", in complex convolution blocks. Real ones have PReLU, U-Nets (C)ReLU.
        kernel_size: odd, of the dual and the "conv" primal blocks; the U-Net keeps 3.
        residual: False gives the blocks of the original pd2.py, which do not add their input.
        image_factor: typical image intensity; the blocks see images divided by it.
        y_norm: "zscore" per sample; "zscore-column", the cone-beam original, has one mean and deviation per detector
            column; "magmax" divides by the largest magnitude of the sample.
        output_abs: return the magnitude.
        primal_padding: borders of the "conv" primal, "replicate" (2D default) or "zeros" (3D default).
        angular_padding: "circular" wraps the angles (2D: last axis, 3D: second to last, as in the contract). Right for
            full scans and what the papers did everywhere, even for limited-angle data and k-space. Use "replicate"
            for limited-angle data and when the measurement is an image (super-resolution).
        masked: Fourier operators apply the sampling mask inside the network; False is the original behaviour.
        checkpointing: recompute the blocks in the backward pass, for 3D training.
    """

    def __init__(self, n_primary=5, n_dual=5, n_iterations=10, primal="conv", init="zeros", dim=2, complex_primal=False,
                 complex_dual=False, complex_activation="cmodrelu", kernel_size=3, residual=True,
                 image_factor=1.0, y_norm="zscore", output_abs=False, primal_padding=None, angular_padding="circular",
                 masked=False, checkpointing=False):
        super().__init__()
        primal_padding = primal_padding or ("replicate" if dim == 2 else "zeros")
        for name, value, allowed in (
                ("dim", dim, (2, 3)), ("primal", primal, ("conv", "unet")), ("init", init, ("zeros", "x0")),
                ("y_norm", y_norm, ("zscore", "zscore-column", "magmax")),
                ("complex_activation", complex_activation, ("cmodrelu", "crelu")),
                ("primal_padding", primal_padding, ("replicate", "zeros")),
                ("angular_padding", angular_padding, ("circular", "replicate"))):
            if value not in allowed:
                raise ValueError(f"{name}={value!r} is not one of {allowed}")
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size={kernel_size} must be odd")
        if complex_primal and not complex_dual:
            raise ValueError("a complex primal needs complex_dual=True")
        self.n_primary, self.n_dual, self.dim = n_primary, n_dual, dim
        self.init, self.y_norm, self.image_factor = init, y_norm, image_factor
        self.complex_primal, self.complex_dual = complex_primal, complex_dual
        self.output_abs, self.masked, self.checkpointing = output_abs, masked, checkpointing

        wrap = {2: -1, 3: -3}[dim] if angular_padding == "circular" else None

        def stack(is_complex, in_channels, out_channels, conv):
            act = partial(nn.PReLU, FEATURES)
            if is_complex:
                act = cnn.CReLU if complex_activation == "crelu" else partial(cnn.AdaptiveCmodReLU, FEATURES)
            return nn.Sequential(conv(in_channels, FEATURES, kernel_size), act(),
                                 conv(FEATURES, FEATURES, kernel_size), act(),
                                 conv(FEATURES, out_channels, kernel_size))

        def primal_block():
            if primal == "unet":
                layers = UNet(dim, n_primary + 1, n_primary, complex_primal)
            else:
                conv = getattr(cnn if complex_primal else nn, f"Conv{dim}d")
                conv = partial(PadConv, conv) if primal_padding == "replicate" else partial(conv, padding=kernel_size // 2)
                layers = stack(complex_primal, n_primary + 1, n_primary, conv)
            weight = torch.zeros(1, n_primary, *[1] * dim, dtype=torch.cfloat if complex_primal else torch.float32)
            if complex_primal:
                weight += torch.finfo(torch.cfloat).eps
            return Block(layers, weight, residual)

        def dual_block():
            conv = partial(PadConv, getattr(cnn if complex_dual else nn, f"Conv{dim}d"), circular=wrap)
            weight = torch.ones(1, n_dual, *[1] * dim, dtype=torch.cfloat if complex_dual else torch.float32)
            return Block(stack(complex_dual, n_dual + 2, n_dual, conv), weight, residual)

        self.primal_blocks = nn.ModuleList(primal_block() for _ in range(n_iterations))
        self.dual_blocks = nn.ModuleList(dual_block() for _ in range(n_iterations))

    def _swap(self, y):
        """(rows, angles, columns) <-> (angles, rows, columns), the order in which the cone-beam original convolves."""
        return y.transpose(-3, -2) if self.dim == 3 else y

    def _offset_scale(self, y):
        if self.y_norm == "magmax":
            offset, scale = 0.0, y.abs().amax(tuple(range(1, y.ndim)), keepdim=True)
        else:
            axes = (2, 3) if self.y_norm == "zscore-column" else tuple(range(2, y.ndim))
            offset, scale = y.mean(axes, keepdim=True), y.std(axes, keepdim=True)
        return offset, torch.where(scale > 0, scale, 1.0)  # blank measurements

    def _run(self, block, *args):
        if not (self.checkpointing and torch.is_grad_enabled()):
            return block(*args)
        return checkpoint(block, *args, use_reentrant=False,
                          context_fn=lambda: (nullcontext(), _frozen_statistics(block)))

    def forward(self, x0, y, physics):
        if x0.shape[1] != 1 or y.shape[1] != 1:
            raise ValueError(f"x0 and y must have one channel, not {x0.shape[1]} and {y.shape[1]}")
        if y.is_complex() != self.complex_dual:
            raise ValueError(f"complex_dual={self.complex_dual} does not fit measurements of type {y.dtype}")
        forward = physics.A if self.masked else physics.transform
        offset, scale = self._offset_scale(y)
        g = self._swap((y - offset) / scale)
        h = g.new_zeros(len(g), self.n_dual, *g.shape[2:])
        if self.init == "x0":
            f = x0.expand(-1, self.n_primary, *x0.shape[2:]) / self.image_factor
        else:
            dtype = x0.dtype.to_complex() if self.complex_primal else x0.dtype.to_real()
            f = x0.new_zeros(len(x0), self.n_primary, *x0.shape[2:], dtype=dtype)

        # the magnitude is not linear: only then each dual channel needs its own back-projection
        per_channel = self.complex_dual and not self.complex_primal
        for primal, dual in zip(self.primal_blocks, self.dual_blocks):
            projection = (forward(f.mean(1, keepdim=True) * self.image_factor) - offset) / scale
            h = self._run(dual, h, self._swap(projection), g)
            image = self._swap(h if per_channel else h.mean(1, keepdim=True)) * scale + offset
            image = physics.backproject(image) / self.image_factor
            if not self.complex_primal:
                image, f = (t.abs() if t.is_complex() else t for t in (image, f))
            f = self._run(primal, f, image.mean(1, keepdim=True))
        out = f.mean(1, keepdim=True) * self.image_factor
        return out.abs() if self.output_abs else out


@contextmanager
def _frozen_statistics(module):
    """The second run of a checkpointed block must not update the running statistics of the batch normalisation again."""
    norms = [m for m in module.modules() if hasattr(m, "momentum")]
    momenta = [m.momentum for m in norms]
    for m in norms:
        m.momentum = 0.0
    try:
        yield
    finally:
        for m, momentum in zip(norms, momenta):
            m.momentum = momentum


def _preset(name, capability, paper, model_ids=None, **defaults):
    factory = partial(PrimalDualNetwork, **defaults)
    factory.__qualname__, factory.__doc__ = PrimalDualNetwork.__qualname__, PrimalDualNetwork.__doc__
    register(name, capability, paper, model_ids)(factory)


_UNET = {"n_primary": 4, "n_iterations": 2, "primal": "unet", "init": "x0"}
_FOURIER = {"complex_dual": True, "y_norm": "magmax"}
_COMPLEX = {"complex_primal": True, "output_abs": True}
_CRELU = {"complex_activation": "crelu"}
_BIG = {"n_primary": 5, "n_iterations": 10}

_REAL = Capability(modality=("mri", "ct"), task=("recon", "sr"), dim=("2d", "3d"), domain=("dual", "image"),
                   sampling=("radial", "parallel", "fan", "cone", "image"), coils=("single",), needs_physics=True, memory="high")
# CT only as super-resolution, through the Fourier transform of the image
_KSPACE = Capability(modality=("mri", "ct"), task=("recon", "sr"), dim=("2d", "3d"), domain=("dual", "image"),
                     sampling=("cartesian", "image"), dtype=("real", "complex"), coils=("single",), needs_physics=True,
                     memory="high")

_preset("pd-net", _REAL, "10.1016/j.neunet.2023.08.004")
_preset("pd-unet", _REAL, "10.1016/j.neunet.2023.08.004", **_UNET)
_preset("fourier-pdnet", _KSPACE, "10.1038/s41598-025-96071-x",
        {3: _COMPLEX, 4: {}, 6: {**_COMPLEX, "residual": False}, 33: {**_COMPLEX, **_CRELU}, 44: _CRELU}, **_FOURIER)
_preset("fourier-pdunet", _KSPACE, "10.1038/s41598-025-96071-x",
        {5: {}, 7: {"residual": False}, 11: _COMPLEX, 55: _CRELU, 111: {**_COMPLEX, **_CRELU},
         555: {**_BIG, **_CRELU}, 1111: {**_BIG, **_COMPLEX, **_CRELU},
         556: {**_BIG, "n_iterations": 5, "kernel_size": 21, **_CRELU}}, **_FOURIER, **_UNET)
