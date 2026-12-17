"""Parallel- and fan-beam CT, view selection, transmission noise and HU conversion.

Own ray-driven projector instead of deepinv.physics.Tomography, whose detector cannot be set, whose image centre is half a
pixel off at 256x256, and whose fan beam has neither the ray length in A nor the cosine and distance weights in the FBP.
`hu2mu`, `mu2hu`: pd-unet (ct branch) utilities/transforms.py, MIT, Copyright (c) 2022 phernst.

Geometry (shared with cone.py): view angle a in degrees, x to the right (columns), y down (rows), origin at the image
centre. Rays run along (sin a, cos a) and detector pixels count along (cos a, -sin a), as in deepinv. Lengths in mm.
"""
import math

import torch
import yaml
from torch.nn.functional import grid_sample

from patternenhancer import ROOT

from .base import Operator, register_operator

SAMPLES = 2 ** 26  # interpolated values held at once: 256 MB


def hu2mu(x, mu_water=0.02):
    return x * mu_water / 1000 + mu_water


def mu2hu(x, mu_water=0.02):
    return (x - mu_water) / mu_water * 1000


def ct_noise(y, I0, sigma_e=0.0, generator=None):
    """Line integrals measured with `I0` photons per ray and electronic noise of `sigma_e` counts; at least one count is left."""
    counts = torch.poisson(I0 * torch.exp(-y), generator=generator)
    counts = counts + sigma_e * torch.randn(y.shape, dtype=y.dtype, device=y.device, generator=generator)
    return -torch.log(counts.clamp(min=1) / I0)


def select_views(n_angles, arc, kind, *, every=None, degrees=None, start=0.0, indices=None, count=None, generator=None):
    """Indices into the `n_angles` views spread evenly over `arc` degrees.

    "full"; "sparse-view": every `every`-th; "limited-angle": the contiguous `degrees` from `start` (degrees);
    "limited-view": the given `indices`, or `count` random ones. Detector truncation is a smaller `n_detectors`.
    """
    if kind == "full":
        return torch.arange(n_angles)
    if kind == "sparse-view":
        return torch.arange(0, n_angles, every)
    if kind == "limited-angle":
        if not 0 < degrees <= arc:
            raise ValueError(f"degrees={degrees} is not in (0, {arc}]")
        first, n = round(start * n_angles / arc), max(1, round(degrees * n_angles / arc))
        return (first + torch.arange(n)) % n_angles
    if kind == "limited-view":
        if (indices is None) == (count is None):
            raise ValueError("limited-view needs either indices or count")
        if indices is None:
            return torch.randperm(n_angles, generator=generator)[:count].sort().values
        indices = torch.as_tensor(indices)
        if indices.min() < 0 or indices.max() >= n_angles:
            raise ValueError(f"view indices must be in [0, {n_angles})")
        return indices
    raise ValueError(f"unknown view selection {kind!r}")


class Linear(torch.autograd.Function):
    """A linear map and its adjoint, each the other's gradient, so that unrolled networks store no interpolation grids."""

    @staticmethod
    def forward(x, function, adjoint):
        return function(x)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.function, ctx.adjoint = inputs[1:]

    @staticmethod
    def backward(ctx, grad):
        return Linear.apply(grad, ctx.adjoint, ctx.function), None, None


def apodised_ramp(n, name, device=None):
    """Frequency response of the ramp filter for n detector pixels of unit pitch, zero-padded to a power of two."""
    if name not in ("hann", "ramp"):
        raise ValueError(f"filter={name!r} is not 'hann' or 'ramp'")
    size = 2 ** math.ceil(math.log2(max(64, 2 * n)))
    k = torch.arange(size, dtype=torch.float64)
    k = torch.minimum(k, size - k)
    # sampled in space, not |f|: keeps the right mean value (Kak and Slaney, eq. 3.61)
    h = torch.where(k % 2 == 1, -1 / (math.pi * k.clamp(min=1)) ** 2, 0.0)
    h[0] = 0.25
    response = torch.fft.rfft(h).real
    if name == "hann":
        # the symmetric window, half a bin off centre, as in scikit-image and torch_radon
        window = torch.hann_window(size, periodic=False, dtype=torch.float64)
        response *= torch.fft.fftshift(window)[:len(response)]
    return response.float().to(device)


def filter_detector(y, response, dim):
    size = 2 * (len(response) - 1)
    response = response.view(-1, *[1] * (-dim - 1))
    return torch.fft.irfft(torch.fft.rfft(y, size, dim) * response, size, dim).narrow(dim, 0, y.shape[dim])


def _sample(image, grid):
    return grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def _sample_adjoint(values, grid, size):
    """Exact transpose of `_sample`: the kernel its backward pass calls, so no forward pass, and inference mode works."""
    image = values.new_zeros(*values.shape[:2], *size)  # only its shape is used
    return torch.ops.aten.grid_sampler_2d_backward(values, image, grid, 0, 0, False, [True, False])[0]


class TomographyBase(Operator):
    """Constructor, view angles and filtered back-projection step shared by the 2D and the cone-beam operators.

    Args:
        geometry: name of a file in Cargo/geometries with any of the other arguments; those given explicitly win.
        others: see `_setup`.
    """

    batch_params = ("angles",)

    def __init__(self, geometry=None, **config):
        super().__init__()
        if geometry is not None:
            config = {**yaml.safe_load((ROOT / "Cargo" / "geometries" / f"{geometry}.yaml").read_text()), **config}
        self.config = config
        self._setup(**config)

    def _set_angles(self, angles, n_angles, arc):
        if angles is None:
            if n_angles is None:
                raise ValueError("give angles or n_angles")
            angles = torch.arange(n_angles) * (arc / n_angles)
        # (1, views), or (B, views) if they differ between samples; part of the configuration, so not in the state dict
        self.register_buffer("angles", torch.atleast_2d(torch.as_tensor(angles, dtype=torch.float32)), persistent=False)

    def update(self, **params):
        if "angles" in params:
            angles = torch.atleast_2d(torch.as_tensor(params["angles"])).to(self.angles)
            params["angles"] = angles[:1] if (angles == angles[:1]).all() else angles
        super().update(**params)

    def _check(self, x, shape):
        if tuple(x.shape[2:]) != tuple(shape):
            raise ValueError(f"expected (B, C, {', '.join(map(str, shape))}), got {tuple(x.shape)}")
        if len(self.angles) not in (1, len(x)):
            raise ValueError(f"{len(x)} samples, but view angles for {len(self.angles)}: call update(angles=...)")
        return x.to(torch.promote_types(x.dtype, torch.float32))  # autocast hands over half precision

    def init(self, y):
        return self.backproject(y)

    def A_dagger(self, y, **kwargs):
        return self.backproject(y)

    def refine(self, factor):
        size = [n * factor for n in self.img_size]
        if any(n != int(n) for n in size):
            raise ValueError(f"image size {self.img_size} times {factor} is not a whole number of pixels")
        finer = {"img_size": [int(n) for n in size], "pixel_spacing": self.pixel_spacing / factor, "angles": self.angles}
        return type(self)(**{**self.config, **finer}).to(self.angles.device)


@register_operator("ct-parallel")
class ParallelBeam(TomographyBase):
    """x (B, C, H, W) in 1/mm -> line integrals (B, C, detectors, views).

    `A` is Joseph's method (one linear interpolation per image row or column crossed). `backproject` is the filtered
    back-projection, pixel-driven; its views count as evenly spread over the arc, whichever were selected, as in pd-unet.
    """

    def _setup(self, img_size, n_detectors, angles=None, n_angles=None, arc=180, pixel_spacing=1.0, detector_spacing=1.0,
               filter="hann"):
        self.img_size = tuple(img_size)
        self.n_detectors, self.pixel_spacing = n_detectors, pixel_spacing
        self.pitch = detector_spacing  # at the rotation axis
        self._set_angles(angles, n_angles, arc)
        self.register_buffer("response", apodised_ramp(n_detectors, filter), persistent=False)

    def _detector(self):
        """Detector positions in mm, scaled to the rotation axis."""
        n = self.n_detectors
        return (torch.arange(n, device=self.angles.device) - (n - 1) / 2) * self.pitch

    def _rays(self, sin, cos):
        """A point on each ray and its direction, as (x, y) pairs."""
        s = self._detector()
        return (s * cos, -s * sin), (sin, cos)

    def _footprint(self, along, across):
        """Detector position in mm and back-projection weight of pixels at these positions along and across the central ray."""
        return across, torch.ones_like(across)

    def _preweight(self, y):
        return y

    def _ray_grid(self, angles, dtype):
        """Sampling positions (samples, views * detectors, steps, 2) and the ray length per step."""
        a = torch.deg2rad(angles)[..., None]
        (ox, oy), (dx, dy) = self._rays(a.sin(), a.cos())
        norm = torch.hypot(dx, dy)
        dx, dy = torch.broadcast_tensors(dx / norm, dy / norm, ox)[:2]
        (h, w), p = self.img_size, self.pixel_spacing
        steep = dy.abs() > dx.abs()  # step over rows, otherwise over columns
        n = torch.arange(max(h, w), device=a.device)
        col, row = (n - (w - 1) / 2) * p, (n - (h - 1) / 2) * p
        ox, oy, dx, dy, steep = (t[..., None] for t in (ox, oy, dx, dy, steep))
        # the dummy 1 keeps the branch that is not taken finite
        x = torch.where(steep, ox + (row - oy) * dx / torch.where(steep, dy, 1), col)
        y = torch.where(steep, row, oy + (col - ox) * dy / torch.where(steep, 1, dx))
        grid = torch.stack([x * 2 / (p * w), y * 2 / (p * h)], -1).flatten(1, 2).to(dtype)
        return grid, (p / torch.where(steep, dy, dx).abs()).flatten(1).to(dtype)

    def _pixel_grid(self, angles, dtype):
        """Detector positions (samples * views, H, W, 2) and weights (samples, views, 1, H, W)."""
        (h, w), p = self.img_size, self.pixel_spacing
        y = ((torch.arange(h, device=angles.device) - (h - 1) / 2) * p)[:, None]
        x = (torch.arange(w, device=angles.device) - (w - 1) / 2) * p
        a = torch.deg2rad(angles)[..., None, None]
        s, weight = self._footprint(x * a.sin() + y * a.cos(), x * a.cos() - y * a.sin())
        s = s * 2 / (self.pitch * self.n_detectors)
        return torch.stack([s, torch.zeros_like(s)], -1).flatten(0, 1).to(dtype), weight[:, :, None].to(dtype)

    def _chunks(self, angles, values_per_view):
        return angles.split(max(1, SAMPLES // values_per_view), 1)

    def _project(self, angles, x):
        image = x.reshape(len(angles), -1, *self.img_size)
        out = []
        for a in self._chunks(angles, x.shape[0] * x.shape[1] * self.n_detectors * max(self.img_size)):
            grid, step = self._ray_grid(a, x.dtype)
            out.append((_sample(image, grid).sum(-1) * step[:, None]).unflatten(-1, (a.shape[1], -1)))
        return torch.cat(out, 2).transpose(-2, -1).reshape(*x.shape[:2], self.n_detectors, -1)

    def _project_adjoint(self, angles, y):
        y_ = y.reshape(len(angles), -1, *y.shape[2:]).transpose(-2, -1)
        out, first, steps = 0, 0, max(self.img_size)
        for a in self._chunks(angles, y.shape[0] * y.shape[1] * self.n_detectors * steps):
            grid, step = self._ray_grid(a, y.dtype)
            values = y_[:, :, first:first + a.shape[1]].flatten(2) * step[:, None]
            out = out + _sample_adjoint(values[..., None].expand(-1, -1, -1, steps), grid, self.img_size)
            first += a.shape[1]
        return out.reshape(*y.shape[:2], *self.img_size)

    def _smear(self, angles, q):
        """Pixel-driven weighted back-projection."""
        q_ = q.reshape(len(angles), -1, *q.shape[2:])
        out, first = 0, 0
        for a in self._chunks(angles, q.shape[0] * q.shape[1] * math.prod(self.img_size)):
            grid, weight = self._pixel_grid(a, q.dtype)
            views = q_[..., first:first + a.shape[1]].permute(0, 3, 1, 2).flatten(0, 1)[:, :, None]
            out = out + (_sample(views, grid).unflatten(0, (len(a), -1)) * weight).sum(1)
            first += a.shape[1]
        return out.reshape(*q.shape[:2], *self.img_size)

    def _smear_adjoint(self, angles, x):
        image = x.reshape(len(angles), 1, -1, *self.img_size)
        out = []
        for a in self._chunks(angles, x.shape[0] * x.shape[1] * math.prod(self.img_size)):
            grid, weight = self._pixel_grid(a, x.dtype)
            views = _sample_adjoint((image * weight).flatten(0, 1), grid, (1, self.n_detectors))
            out.append(views[:, :, 0].unflatten(0, (len(a), -1)))
        return torch.cat(out, 1).permute(0, 2, 3, 1).reshape(*x.shape[:2], self.n_detectors, -1)

    def _bind(self, function):
        angles = self.angles  # the ones of this call: update() may come before the backward pass
        return lambda x: function(angles, x)

    def A(self, x, **kwargs):
        x = self._check(x, self.img_size)
        return Linear.apply(x, self._bind(self._project), self._bind(self._project_adjoint))

    def A_adjoint(self, y, **kwargs):
        y = self._check(y, (self.n_detectors, self.angles.shape[1]))
        return Linear.apply(y, self._bind(self._project_adjoint), self._bind(self._project))

    def backproject(self, y):
        y = self._check(y, (self.n_detectors, self.angles.shape[1]))
        q = filter_detector(self._preweight(y), self.response, -2) * (math.pi / (self.angles.shape[1] * self.pitch))
        return Linear.apply(q, self._bind(self._smear), self._bind(self._smear_adjoint))


@register_operator("ct-fan")
class FanBeam(ParallelBeam):
    """As `ParallelBeam`, with a point source and a flat detector; `detector_spacing` is measured on the detector.

    shortcut: no Parker weights, so `backproject` of an arc below 360 degrees is only approximate; add them if a short
    scan must be quantitative without a network.
    """

    def _setup(self, img_size, n_detectors, source_distance, detector_distance, arc=360, detector_spacing=1.0, **config):
        self.source = source_distance
        magnification = (source_distance + detector_distance) / source_distance
        super()._setup(img_size, n_detectors, arc=arc, detector_spacing=detector_spacing / magnification, **config)

    def _rays(self, sin, cos):
        s = self._detector()
        return (-self.source * sin, -self.source * cos), (s * cos + self.source * sin, -s * sin + self.source * cos)

    def _footprint(self, along, across):
        u = self.source / (self.source + along)
        return across * u, u ** 2

    def _preweight(self, y):
        return y * (self.source / torch.hypot(self._detector(), torch.tensor(self.source)))[:, None]
