"""Multi-coil Cartesian MRI, 2D and 3D, with simulated and ESPIRiT coil maps.

DeepInverse has the same operator, but both its coil map functions need sigpy, which is not a dependency.

`simulate_coil_maps` is MRUnder utils/Coils.py generateBirdcageCSM, Copyright 2019, Soumick Chatterjee &
OvGU:ESF:MEMoRIAL, itself from ismrmrd-python-tools after mri_birdcage.m of Jeff Fessler's IRT. Changes: vectorised,
3D, seeded variation of the coil positions.
"""
import math

import torch

from .base import Operator, register_operator
from .cartesian import Cartesian
from .fft import centre_crop, centre_pad, ifftc


def simulate_coil_maps(img_size, coils=8, seed=None, radius=1.5):
    """Birdcage-style maps (coils, *img_size), root-sum-of-squares 1. `radius` is relative to half the field of view.

    Without a seed the coils are evenly spaced (the MRUnder maps); with one, the array is turned and each coil displaced.
    3D: the coils are staggered along the first axis.
    """
    angle = 2 * math.pi * torch.arange(coils, dtype=torch.float64) / coils
    phase, distance = -angle, torch.full((coils,), float(radius), dtype=torch.float64)
    if seed is not None:
        generator = torch.Generator().manual_seed(int(seed))
        turn, jitter, stretch = torch.rand(1 + 2 * coils, dtype=torch.float64, generator=generator).split([1, coils, coils])
        angle = angle + 2 * math.pi * turn + (jitter - 0.5) * math.pi / coils
        distance = distance * (0.9 + 0.2 * stretch)
    axes = [(torch.arange(n, dtype=torch.float64) - n / 2) / (n / 2) for n in img_size]
    *z, y, x = torch.meshgrid(*axes, indexing="ij")
    shape = (-1,) + (1,) * len(img_size)
    dx, dy = x - (distance * angle.cos()).view(shape), y - (distance * angle.sin()).view(shape)
    square = dx ** 2 + dy ** 2
    if z:
        square = square + (z[0] - 0.5 * (-1.0) ** torch.arange(coils).view(shape)) ** 2
    maps = torch.polar(square.rsqrt(), torch.atan2(dx, -dy) + phase.view(shape))
    return (maps / maps.abs().square().sum(0).sqrt()).to(torch.cfloat)


def as_maps(coil_maps, img_size):
    """Maps as (B, coils, *img_size); an integer simulates that many coils."""
    maps = simulate_coil_maps(img_size, coil_maps) if isinstance(coil_maps, int) else torch.as_tensor(coil_maps)
    if not maps.is_complex() or tuple(maps.shape[-len(img_size):]) != tuple(img_size):
        raise ValueError(f"coil maps must be complex and end with {tuple(img_size)}, got {maps.dtype} {tuple(maps.shape)}")
    return maps.reshape(-1, *maps.shape[-len(img_size) - 1:])


def refine_maps(maps, factor):
    """Linear interpolation to a grid `factor` times finer, normalised again; voxel positions as in Cartesian."""
    for axis in range(2, maps.ndim):
        n = maps.shape[axis]
        at = ((torch.arange(round(n * factor), device=maps.device) + 0.5) / factor - 0.5).clamp(0, n - 1)
        low = at.floor().long()
        weight = (at - low).view(-1, *[1] * (maps.ndim - 1 - axis))
        high = (low + 1).clamp(max=n - 1)
        maps = maps.index_select(axis, low) * (1 - weight) + maps.index_select(axis, high) * weight
    return maps / maps.abs().square().sum(1, keepdim=True).sqrt().clamp_min(1e-6)


def espirit(y, calib=24, kernel=6, threshold=0.02, crop=0.9):
    """Coil maps (B, coils, *spatial) from k-space with a fully sampled centre of `calib` samples per axis.

    Uecker et al., MRM 2014 (doi 10.1002/mrm.24751), one set of maps. Their phase is relative to the first coil, and they
    are zero where the largest eigenvalue is below `crop` (no signal).
    """
    coils, size = y.shape[1], y.shape[2:]
    dims = tuple(range(-len(size), 0))
    if any(n < calib for n in size) or calib < kernel:
        raise ValueError(f"need kernel <= calib <= image size, got {kernel}, {calib}, {tuple(size)}")
    maps = []
    for k in centre_crop(y, [calib] * len(size), dims):
        for axis in range(1, k.ndim):
            k = k.unfold(axis, kernel, 1)
        patches = k.movedim(0, len(size)).reshape((calib - kernel + 1) ** len(size), -1)
        _, s, rows = torch.linalg.svd(patches, full_matrices=False)
        gram = y.new_zeros(*size, coils, coils)  # the projection onto the signal space, per pixel
        for row in rows[s > threshold * s[0]]:
            image = ifftc(centre_pad(row.reshape(coils, *[kernel] * len(size)), size, dims), dims).movedim(0, -1)
            gram += image[..., :, None] * image[..., None, :].conj()
        # on the CPU: for nearly rank-one matrices, which these are, cuSOLVER's batched eigh gives wrong vectors or NaN
        # without an error (CUDA 12.6, single and double precision)
        values, vectors = (z.to(y.device) for z in torch.linalg.eigh(gram.cpu() * (math.prod(size) / kernel ** len(size))))
        vector = vectors[..., -1]
        vector = vector * torch.exp(-1j * vector[..., :1].angle())
        maps.append((vector * (values[..., -1:] > crop)).movedim(-1, 0))
    return torch.stack(maps)


@register_operator("multicoil")
class MultiCoil(Cartesian):
    """y = mask * F (coil_maps * x): x (B, 1, *spatial), y (B, coils, *spatial), 2D or 3D by `img_size`.

    The maps must have root-sum-of-squares 1 inside the object. An integer `coil_maps` simulates that many coils.
    """

    batch_params = ("mask", "coil_maps")

    def __init__(self, img_size, mask=None, coil_maps=None, fine=1.0):
        super().__init__(img_size, mask, fine)
        self.dims = tuple(range(-len(self.img_size), 0))
        grid = [round(n * fine) for n in self.img_size]
        self.register_buffer("coil_maps", None if coil_maps is None else as_maps(coil_maps, grid))

    def transform(self, x):
        if self.coil_maps is None:
            raise ValueError("multicoil has no coil_maps: give them to the operator or in the batch's params")
        if x.ndim != self.coil_maps.ndim:  # a time axis would be taken for the coils
            raise ValueError(f"multicoil takes (B, 1, {', '.join(map(str, self.img_size))}) images, got {tuple(x.shape)}")
        return super().transform(self.coil_maps * x)

    def backproject(self, y):
        return (self.coil_maps.conj() * super().backproject(y)).sum(1, keepdim=True)

    def init(self, y):
        return self.backproject(y)

    A_dagger = Operator.A_dagger  # the zero-filled image is the pseudo-inverse for one coil only

    def refine(self, factor):
        return type(self)(self.img_size, self.mask, refine_maps(self.coil_maps, factor), factor).to(self.mask.device)
