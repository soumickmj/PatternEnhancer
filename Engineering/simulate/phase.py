"""Smooth synthetic phase for magnitude-only MRI, so that complex models can be trained on it."""
import itertools
import math

import torch


def synthetic_phase(shape, generator, order=2, polynomial=math.pi, b0=1.0):
    """Phase in radians on an image of size `shape`: a random constant, a random polynomial up to `order` (coil and eddy
    current phase) of at most `polynomial` rad, and a smooth random field (B0 inhomogeneity) of at most `b0` rad."""
    axes = [torch.linspace(-1, 1, n) if n > 1 else torch.zeros(1) for n in shape]
    phase = torch.zeros(shape)
    for powers in itertools.product(range(order + 1), repeat=len(shape)):
        if 1 <= sum(powers) <= order:
            term = 2 * torch.rand((), generator=generator) - 1
            for d, p in enumerate(powers):
                term = term * (axes[d] ** p).reshape([-1 if i == d else 1 for i in range(len(shape))])
            phase = phase + term
    phase = _limit(phase, polynomial)
    field = torch.randn([4] * len(shape), generator=generator)
    for d, n in enumerate(shape):  # each axis interpolated with a cosine series: smooth, and works for any number of axes
        k, j = torch.arange(4.0), (torch.arange(n) + 0.5) / n
        basis = torch.cos(math.pi * j[:, None] * k)
        field = torch.movedim(torch.tensordot(basis, field, ([1], [d])), 0, d)
    return 2 * math.pi * torch.rand((), generator=generator) + phase + _limit(field, b0)


def _limit(field, peak):
    field = field - field.mean()
    return field * (peak / field.abs().max().clamp_min(1e-12))
