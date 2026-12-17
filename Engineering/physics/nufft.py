"""Non-Cartesian MRI on torchkbnufft: radial, spiral or any 2D trajectory, and stack-of-stars.

A trajectory `om` is (B, 2, samples) in radians per pixel, [-pi, pi], rows in image axis order (H, W). K-space has the
scale of the orthonormal centred FFT: a trajectory on the Cartesian grid gives `fftc(x)`.

`radial_trajectory` follows MRUnder RadialUndersampling/GoldenAngle.py and pd-unet (mri) utilities/pyn/sampler.py,
Copyright 2019, Mario Breitkopf, Soumick Chatterjee & OvGU:ESF:MEMoRIAL; vectorised, with an offset.
"""
import math

import torch
from torchkbnufft import KbNufft, KbNufftAdjoint, calc_density_compensation_function

from .base import Operator, register_operator
from .cartesian import Cartesian
from .multicoil import as_maps, refine_maps

GOLDEN_ANGLE = 111.246117975  # degrees, as in MRUnder


def radial_trajectory(n, spokes, kind="golden-angle", offset=0.0):
    """Diametric spokes of 2n samples for an n x n image, spoke after spoke: (2, spokes * 2n).

    Spoke i points to (sin, cos)(offset + i * step) in (H, W); the step is the golden angle or 180 / spokes degrees.
    """
    steps = {"golden-angle": GOLDEN_ANGLE, "equidistant": 180 / spokes}
    if kind not in steps:
        raise ValueError(f"unknown radial trajectory {kind!r}; known: {', '.join(steps)}")
    angle = torch.deg2rad((offset + torch.arange(spokes, dtype=torch.float64) * steps[kind]) % 360)
    readout = torch.linspace(-math.pi, math.pi, 2 * n, dtype=torch.float64)
    return (torch.stack([angle.sin(), angle.cos()])[..., None] * readout).flatten(1).float()


def spiral_trajectory(n, arms, turns=8.0, offset=0.0):
    """Archimedean spiral arms from the centre to pi, arm after arm: (2, arms * samples); `offset` in degrees.

    Fully sampled for an n x n image when arms * turns >= n / 2.
    """
    samples = math.ceil(math.pi * turns * n)  # Nyquist spacing along the outermost turn
    t = torch.linspace(0, 1, samples, dtype=torch.float64)
    start = math.radians(offset) + 2 * math.pi * torch.arange(arms, dtype=torch.float64)[:, None] / arms
    angle = start + 2 * math.pi * turns * t
    return (math.pi * t * torch.stack([angle.sin(), angle.cos()])).flatten(1).float()


def spoke_samples(om):
    """Samples per spoke if `om` (B, 2, samples) consists of diametric spokes with an even number of samples, else None."""
    ends = (om[0] + om[0, :, :1]).norm(dim=0) < 1e-3
    n = int(ends.int().argmax()) + 1
    if n < 4 or n % 2 or om.shape[-1] % n:
        return None
    spokes = om.unflatten(-1, (-1, n))
    straight = spokes[..., :1] * torch.linspace(1, -1, n, device=om.device)
    return n if (spokes - straight).abs().max() < 1e-3 else None


def _spoke_weights(ends):
    """Relative angular width (B, 1, spokes) of each spoke: golden angles are not evenly spread."""
    angle, order = (torch.atan2(*ends.unbind(1)) % math.pi).sort(-1)
    gap = torch.cat([angle[:, 1:], angle[:, :1] + math.pi], -1) - angle
    weight = (gap + gap.roll(1, -1)) / 2 * (angle.shape[-1] / math.pi)
    # golden-angle gaps stay below twice the mean; a larger one is a sector without data, which no spoke should fill
    return torch.zeros_like(angle).scatter(-1, order, weight.clamp(max=2))[:, None]


@register_operator("nufft")
class Nufft(Operator):
    """y = F_om S x on samples (B, coils, samples), with x (B, 1, H, W).

    `om` defaults to a fully sampled radial trajectory. `coil_maps` (RSS-normalised, see multicoil.py) is optional.
    `legacy_dcf` gives the plain ramp of MRUnder's `dcf`, which the published radial weights were trained with; it adds
    about 0.07 times the image mean as a constant and ignores that golden angles are not evenly spread. "shifted" is the
    ramp one sample off centre that MRUnder's current code and the fixture MRA-RadialGA30sp have.
    """

    batch_params = ("om", "coil_maps")
    complex_image = True

    def __init__(self, img_size, om=None, coil_maps=None, fine=1.0, legacy_dcf=False):
        super().__init__()
        self.img_size = tuple(img_size)
        self.fine, self.legacy_dcf = fine, legacy_dcf
        self.grid = tuple(round(n * fine) for n in self.img_size)  # of the image; k-space belongs to img_size
        plane = self.grid[-2:]
        self.nufft, self.adjoint_nufft = KbNufft(im_size=plane), KbNufftAdjoint(im_size=plane)
        n = max(self.img_size[-2:])
        om = radial_trajectory(n, 2 * n, "equidistant") if om is None else torch.as_tensor(om, dtype=torch.float32)
        self.register_buffer("om", None)
        self.register_buffer("coil_maps", None if coil_maps is None else as_maps(coil_maps, self.grid))
        self.update(om=om.reshape(-1, *om.shape[-2:]))
        self._density = (None, None)

    def update(self, **params):
        om = params.get("om")
        if om is not None:
            if om.ndim != 3 or om.shape[1] != 2 or om.abs().max() > math.pi + 1e-3:
                raise ValueError(f"the trajectory must be (B, 2, samples) in [-pi, pi], got {tuple(om.shape)} "
                                 f"with maximum {float(om.abs().max()):.3g}")
            om = om[:1] if (om == om[:1]).all() else om
            same = self.om is not None and self.om.device == om.device and torch.equal(self.om, om)
            params["om"] = self.om if same else om  # keeps the density, which is slow for a spiral
        super().update(**params)

    @property
    def _scale(self):
        """Keeps intensities: the sum over a finer grid is larger by the number of its pixels per pixel."""
        return 1 / (math.sqrt(math.prod(self.img_size[-2:])) * self.fine ** 2)

    @property
    def _omega(self):
        om = self.om / self.fine
        return om[0] if len(om) == 1 else om  # torchkbnufft broadcasts only an unbatched trajectory

    def _ramp(self):
        """As in Cartesian: fine pixel i sits at (i + 0.5) / fine - 0.5, so the grid centres differ by a shift."""
        shift = [n // 2 + 0.5 - (m // 2 + 0.5) / self.fine for n, m in zip(self.img_size[-2:], self.grid[-2:])]
        return torch.exp(1j * (self.om * self.om.new_tensor(shift)[:, None]).sum(1, keepdim=True))

    def _forward(self, x):
        y = self.nufft(x.to(torch.cfloat), self._omega) * self._scale
        return y if self.fine == 1 else y * self._ramp()

    def _adjoint(self, y):
        y = y if self.fine == 1 else y * self._ramp().conj()
        return self.adjoint_nufft(y, self._omega) * self._scale

    @property
    def density(self):
        """Density compensation (B, 1, samples), scaled so that backproject(transform(x)) is about x.

        Radial: the ramp times the angular width of the spoke. Otherwise torchkbnufft's iterative estimate, which takes seconds for a large trajectory.
        """
        om, density = self._density
        if om is not self.om:  # update() and .to() both replace the tensor
            density = self._radial_density()
            if density is None:
                density = self._iterative_density()
            self._density = (self.om, density)
        return density

    def _radial_density(self):
        n = spoke_samples(self.om)
        if n is None:
            return None
        radius = self.om.norm(dim=1, keepdim=True)
        step = 2 * radius[..., :1] / (n - 1)
        if self.legacy_dcf == "shifted":
            sample = torch.arange(self.om.shape[-1], device=self.om.device) % n
            radius = (sample - n / 2 - 0.5).abs() * step
        area = radius * step * (math.pi * n / self.om.shape[-1])  # of one sample, in rad^2
        if not self.legacy_dcf:
            # the midpoint rule is off by step^2 / 12 at the kink of |r|: without this there is a constant background
            area = torch.where(radius < step, area * 11 / 12, area)
            area = area * _spoke_weights(self.om[..., n - 1::n]).repeat_interleave(n, -1)
        return area * math.prod(self.img_size[-2:]) / (2 * math.pi) ** 2

    def _iterative_density(self):
        size = self.img_size[-2:]
        # the estimate has no defined scale: calibrate it on a smooth object, whose spectrum every trajectory covers
        h, w = (torch.arange(n, device=self.om.device) - n // 2 for n in size)
        blob = torch.exp(-((h[:, None] * 8 / size[0]) ** 2 + (w * 8 / size[1]) ** 2) / 2)[None, None].to(torch.cfloat)
        plain = Nufft(size, self.om).to(self.om.device)
        weights = []
        for om in self.om:
            weight = calc_density_compensation_function(om, size).real
            plain.update(om=om[None])
            image = plain.A_adjoint(weight * plain.A(blob))
            weights.append(weight[0] * (image.conj() * blob).sum().real / image.abs().square().sum())
        return torch.stack(weights)

    def transform(self, x):
        return self._forward(x if self.coil_maps is None else self.coil_maps * x)

    def A(self, x, **kwargs):
        return self.transform(x)

    def A_adjoint(self, y, **kwargs):
        x = self._adjoint(y)
        return x if self.coil_maps is None else (self.coil_maps.conj() * x).sum(1, keepdim=True)

    def backproject(self, y):
        return self.A_adjoint(self.density * y)

    def init(self, y):
        return self.backproject(y)

    def refine(self, factor):
        maps = None if self.coil_maps is None else refine_maps(self.coil_maps, factor)
        return type(self)(self.img_size, self.om, maps, factor).to(self.om.device)

    def fully_sampled(self):
        """Same operator on as many spokes as samples per spoke (2N), the measured ones first. Radial only."""
        return type(self)(self.img_size, self._complete_spokes(), self.coil_maps).to(self.om.device)

    def _complete_spokes(self):
        n = spoke_samples(self.om)
        if n is None:
            raise ValueError("only a radial trajectory can be completed; use soft data consistency")
        spokes = self.om.shape[-1] // n
        angle = torch.rad2deg(torch.atan2(*self.om[..., n - 1::n].unbind(1)))
        step = angle.diff() % 360

        def is_step(value):
            return bool(((step - value).abs() < 0.01).all())

        if is_step(GOLDEN_ANGLE):
            blocks, shift = math.ceil(n / spokes), spokes * GOLDEN_ANGLE
        elif is_step(180 / spokes):
            blocks = max(1, math.ceil(n / spokes))
            shift = 180 / spokes / blocks
        else:
            raise ValueError("the spokes are neither golden-angle nor equidistant; use soft data consistency")
        sin, cos = self.om.unbind(1)
        turns = [math.radians(i * shift) for i in range(blocks)]
        full = torch.cat([torch.stack([sin * math.cos(a) + cos * math.sin(a), cos * math.cos(a) - sin * math.sin(a)], 1)
                          for a in turns], -1)
        return full[..., :max(n, spokes) * n] if is_step(GOLDEN_ANGLE) else full


class _Partitions(Cartesian):
    """The Fourier transform along the partitions, which are the last axis here."""

    dims = (-1,)


@register_operator("stack-of-stars")
class StackOfStars(Nufft):
    """Radial (or any 2D trajectory) in plane, Cartesian along the first axis: x (B, 1, D, H, W), y (B, 1, D, samples).

    `mask` (B, 1, D, 1) selects the measured partitions.
    """

    batch_params = ("om", "mask")

    def __init__(self, img_size, om=None, mask=None, fine=1.0, legacy_dcf=False):
        super().__init__(img_size, om, None, fine, legacy_dcf)
        depth = self.img_size[0]
        mask = torch.ones(depth) if mask is None else torch.as_tensor(mask, dtype=torch.float32)
        self.register_buffer("mask", mask.reshape(-1, 1, depth, 1))
        self.partitions = _Partitions((depth,), fine=fine)

    def transform(self, x):
        k = self.partitions.transform(x[:, 0].movedim(1, -1)).movedim(-1, 1)
        return self._forward(k)[:, None]  # the partitions take the place of torchkbnufft's coils

    def _transform_adjoint(self, y):
        k = self._adjoint(y[:, 0]).movedim(1, -1)
        return self.partitions.backproject(k).movedim(-1, 1)[:, None]

    def A(self, x, **kwargs):
        return self.mask * self.transform(x)

    def A_adjoint(self, y, **kwargs):
        return self._transform_adjoint(self.mask * y)

    def backproject(self, y):
        return self._transform_adjoint(self.density[:, None] * y)

    def refine(self, factor):
        return type(self)(self.img_size, self.om, self.mask, factor).to(self.om.device)

    def fully_sampled(self):
        return type(self)(self.img_size, self._complete_spokes()).to(self.om.device)
