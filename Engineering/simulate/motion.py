"""Rigid in-plane motion during a Cartesian acquisition, for the task `moco`.

Replaces NCC1701 Engineering/transforms/motion.py (Motion2Dv0, Motion2Dv1) and transforms/tio/motion.py
(RandomMotionGhostingFast), Soumick Chatterjee. Same idea (phase-encode lines come from moved copies of the image), but
seeded, with translations and rotations per segment, without interpolation blur, and on the device of the image.
"""
import math

import torch

from patternenhancer.Engineering.physics.fft import fftc, ifftc


def _shear(x, amount, along, by, shift=0.0):
    """Move each line of `x` along axis `along` by `amount * (position on axis by) + shift` pixels (Fourier shift)."""
    n, m = x.shape[along], x.shape[by]
    real = x.real.dtype
    frequency = (torch.arange(n, device=x.device, dtype=real) - n // 2) / n
    distance = amount * (torch.arange(m, device=x.device, dtype=real) - m // 2) + shift
    ramp = torch.exp(-2j * math.pi * frequency[:, None] * distance)
    return ifftc(fftc(x, (along,)) * (ramp if along == -2 else ramp.mT), (along,))


def move(x, degrees, down=0.0, right=0.0):
    """Rotate a complex image (..., H, W) counter-clockwise about its centre, then translate it by pixels.

    A rotation is three shears, so no information is lost. Content leaving the field of view comes back on the other
    side, as it does in k-space.
    """
    angle = math.radians(degrees)
    x = _shear(x, math.tan(angle / 2), -1, -2)
    x = _shear(x, -math.sin(angle), -2, -1, down)
    # the last shear turns the vertical shift into an extra horizontal one: take it back
    return _shear(x, math.tan(angle / 2), -1, -2, right - math.tan(angle / 2) * down)


def corrupt(x, generator, segments=8, degrees=3.0, translation=3.0, axis=None):
    """Complex image as reconstructed when the patient moved `segments - 1` times during the scan.

    `x` is (C, H, W) or (C, D, H, W). The lines along the phase-encode axis (-2 or -1, drawn if None) are acquired in
    order and split at random moments; each segment sees the image rotated by up to +-`degrees` and shifted by up to
    +-`translation` pixels per axis. The segment holding the k-space centre has the pose of `x`: it decides where the
    object appears, so the truth stays aligned with the corrupted image.
    """
    if axis not in (None, -2, -1):
        raise ValueError(f"axis={axis} is not -2, -1 or None")

    def rand(*size):
        return torch.rand(size, generator=generator, device=generator.device, dtype=torch.float64).cpu()

    if axis is None:
        axis = -1 if rand(1) < 0.5 else -2
    n = x.shape[axis]
    if not 1 <= segments <= n:
        raise ValueError(f"segments={segments} is not between 1 and the {n} phase-encode lines")
    cuts = 1 + rand(n - 1).argsort()[:segments - 1]
    segment = (torch.arange(n)[:, None] >= cuts).sum(1)
    poses = (2 * rand(segments, 3) - 1) * torch.tensor([degrees, translation, translation], dtype=torch.float64)
    poses[segment[n // 2]] = 0

    x = x if x.is_complex() else torch.complex(x, torch.zeros_like(x))
    ksp = torch.zeros_like(x)
    for s, pose in enumerate(poses.tolist()):
        lines = (segment == s).to(x.device)
        ksp = torch.where(lines if axis == -1 else lines[:, None], fftc(move(x, *pose) if any(pose) else x), ksp)
    return ifftc(ksp)


class MotionSimulator(torch.nn.Module):
    """Called like `Simulator`; the arguments are those of `corrupt`. There is no operator and no `y`: the corrupted
    image is the network's input."""

    physics, legacy, phase, exact, fine = None, False, None, False, 1  # what `simulate` asks of a simulator

    def __init__(self, **motion):
        super().__init__()
        self.motion = motion

    @torch.no_grad()
    def forward(self, x, seeds, given=None):
        x0 = [corrupt(image, torch.Generator().manual_seed(int(seed)), **self.motion) for image, seed in zip(x, seeds)]
        return {"x": x, "y": None, "x0": torch.stack(x0), "params": {}}
