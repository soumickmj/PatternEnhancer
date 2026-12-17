"""Classical interpolation, the floor every super-resolution model must beat. No parameters, no training."""
import numpy as np
import torch
from torch import nn

from patternenhancer.Bridge.Registry import Capability, register
from patternenhancer.Engineering.physics.sr import _interpolation, _kernel_matrix, _voxels


def _lanczos(d):
    return np.where(np.abs(d) < 3, np.sinc(d) * np.sinc(d / 3), 0)


@register("interpolation", Capability(task=("sr",), dim=("2d", "3d"), sampling=("image",), needs_physics=True))
class Interpolation(nn.Module):
    """The low-resolution image resampled to the operator's grid, at the true sample positions. `mode`: "linear" (trilinear
    in 3D), "cubic" (Keys), "lanczos" (three lobes) or "sinc" (periodic, by the Fourier transform)."""

    def __init__(self, mode="linear"):
        super().__init__()
        if mode not in ("linear", "cubic", "lanczos", "sinc"):
            raise ValueError(f"mode={mode!r} is not linear, cubic, lanczos or sinc")
        self.mode = mode

    def forward(self, x0, y, physics):
        if y.is_complex() or y.shape[2:] != physics.lr_size:
            raise ValueError("interpolation needs an operator that measures a low-resolution image, such as sr-ct")
        out = y
        for axis, (n, m, (step, offset)) in enumerate(zip(x0.shape[2:], physics.lr_size, physics.geometry), 2):
            q = (_voxels(0, n) - offset) / step
            w = _kernel_matrix(_lanczos, q, m) if self.mode == "lanczos" else _interpolation(self.mode, q, m)
            out = torch.tensordot(out, torch.from_numpy(w).to(out), ([axis], [1])).movedim(-1, axis)
        return out
