"""Single-coil Cartesian MRI, 2D and 3D. Same operator as deepinv.physics.MRI, on native complex tensors."""
import math

import torch

from .base import Operator, register_operator
from .fft import centre_crop, centre_pad, fftc, ifftc


@register_operator("cartesian")
class Cartesian(Operator):
    """y = mask * F x. `mask` broadcasts to (B, 1, H, W); `fine` > 1 means x lives on a finer grid than k-space."""

    batch_params = ("mask",)
    complex_image = True
    dims = (-2, -1)

    def __init__(self, img_size, mask=None, fine=1.0):
        super().__init__()
        self.img_size = tuple(img_size)
        self.fine = fine
        mask = torch.ones(1, 1, *self.img_size) if mask is None else torch.as_tensor(mask, dtype=torch.float32)
        self.register_buffer("mask", mask.reshape(-1, 1, *self.img_size))

    def _ramp(self, y):
        """Fine voxel i sits at (i + 0.5) / fine - 0.5, so the two grid centres differ by a sub-voxel shift."""
        ramp = torch.ones((), dtype=y.dtype, device=y.device)
        for d, n in zip(self.dims, self.img_size):
            shift = n // 2 + 0.5 - (round(n * self.fine) // 2 + 0.5) / self.fine
            k = (torch.arange(n, device=y.device) - n // 2) / n
            ramp = ramp * torch.exp(2j * math.pi * shift * k).reshape(-1, *[1] * (-1 - d))
        return ramp

    def transform(self, x):
        k = fftc(x, self.dims)
        if self.fine == 1:
            return k
        # an orthonormal FFT of a grid f times finer per axis is f^(d/2) times larger per axis pair
        scale = (torch.tensor(x.shape[-len(self.dims):]).prod() / torch.tensor(self.img_size).prod()).sqrt().item()
        y = centre_crop(k, self.img_size, self.dims) / scale
        return y * self._ramp(y)

    def backproject(self, y):
        if self.fine == 1:
            return ifftc(y, self.dims)
        size = [round(n * self.fine) for n in self.img_size]
        scale = (torch.tensor(size).prod() / torch.tensor(self.img_size).prod()).sqrt().item()
        return ifftc(centre_pad(y * self._ramp(y).conj(), size, self.dims), self.dims) / scale

    def A(self, x, **kwargs):
        return self.mask * self.transform(x)

    def A_adjoint(self, y, **kwargs):
        return self.backproject(self.mask * y)

    def init(self, y):
        return ifftc(y, self.dims)

    def A_dagger(self, y, **kwargs):
        return self.init(self.mask * y)

    def refine(self, factor):
        return type(self)(self.img_size, self.mask, factor).to(self.mask.device)


@register_operator("cartesian3d")
class Cartesian3D(Cartesian):
    dims = (-3, -2, -1)
