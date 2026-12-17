"""Radial MRI as parallel-beam CT (PD-UNet): by the projection-slice theorem the 1D inverse FFT of a spoke is a projection.

Idea from pd-unet (mri branch) createh5_mri.py and utilities/shiftcut.py, MIT, Copyright (c) 2022 phernst. Changed: a DFT
straight onto the detector pixels replaces the FFT, half-pixel shift, crop to 363 and magnitude, so it is exact, linear
and invertible.
"""
import math

import torch

from .base import register_operator
from .ct import ParallelBeam
from .nufft import radial_trajectory, spoke_samples


def view_angles(om):
    """CT view angles in degrees (B, spokes) of a radial trajectory (B, 2, samples): its spokes turn the other way."""
    n = _samples(om)
    return -torch.rad2deg(torch.atan2(*om[..., n - 1::n].unbind(1)))


def _samples(om):
    n = spoke_samples(om)
    if n is None:
        raise ValueError("a sinogram needs a radial trajectory")
    return n


def _dft(om, img_size, n_detectors):
    """Per-spoke DFT matrix (samples, detectors), spacing of the samples, and the phase (B, 1, samples, spokes) that moves
    the origin from the FFT's pixel N // 2 to the CT operator's image centre."""
    n = _samples(om)
    radius = om[0, :, 0].norm()
    r = torch.linspace(-1, 1, n, device=om.device) * radius
    t = torch.arange(n_detectors, device=om.device) - (n_detectors - 1) / 2
    shift = om.new_tensor([(size - 1) / 2 - size // 2 for size in img_size])
    phase = (om * shift[:, None]).sum(1).unflatten(-1, (-1, n)).transpose(-2, -1)[:, None]
    return torch.exp(-1j * r[:, None] * t), 2 * radius / (n - 1), torch.exp(-1j * phase)


def kspace_to_sinogram(k, om, img_size, n_detectors):
    """Radial k-space (B, C, samples) -> complex line integrals (B, C, detectors, spokes), detector pitch one pixel.

    The result is real up to noise for a real image: take `.real`, or `.abs()` as PD-UNet did.
    """
    dft, dr, phase = _dft(om, img_size, n_detectors)
    k = k.unflatten(-1, (-1, len(dft))).transpose(-2, -1) * phase.conj()
    weight = torch.full((len(dft),), float(dr) / (2 * math.pi), device=k.device)
    weight[[0, -1]] /= 2  # both ends of a spoke are the same frequency
    return (dft.conj() * weight[:, None]).T @ k * math.sqrt(math.prod(img_size))


def sinogram_to_kspace(sinogram, om, img_size):
    """Inverse of `kspace_to_sinogram`, for sinograms that the detector does not truncate."""
    dft, _, phase = _dft(om, img_size, sinogram.shape[-2])
    k = dft @ sinogram.to(dft.dtype) * phase / math.sqrt(math.prod(img_size))
    return k.transpose(-2, -1).flatten(-2)


@register_operator("radial-sinogram")
class RadialSinogram(ParallelBeam):
    """Magnitude image x (B, 1, H, W) -> the sinogram of its radial k-space (B, 1, detectors, spokes).

    By default 2N equidistant spokes and ceil(sqrt(2) N) detectors: 512 and 363 for N = 256, as in PD-UNet.
    """

    def _setup(self, img_size, spokes=None, kind="equidistant", angles=None, n_detectors=None, pixel_spacing=1.0, **config):
        n = max(img_size)
        if angles is None:
            angles = view_angles(radial_trajectory(n, spokes or 2 * n, kind)[None])
        n_detectors = n_detectors or math.ceil(math.sqrt(2) * n * pixel_spacing)
        super()._setup(img_size, n_detectors, angles, pixel_spacing=pixel_spacing, **config)
