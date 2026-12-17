"""Super-resolution degradations: image in, smaller image out.

Every operator here is separable, so it is one small dense matrix per axis. The adjoint is the (conjugate) transpose of that
very matrix, boundaries included, and every row sums to 1, so constants (HU offsets) survive up to rounding.

Coordinates are HR voxel indices. LR sample m of an axis sits at `offset + step * m`; `init`, `backproject`, `refine` and
`lr_affine` all use these positions, so nothing shifts by a fraction of a voxel. With `fine` = f, HR voxel i of the finer
grid sits at (i + 0.5) / f - 0.5 (same field of view, as in torch.nn.functional.interpolate with align_corners=False).

`centre_ratio_size` is ported from mrunder/CartesianUndersampling/CenterMask.py and FTSuperResDynMRI/utils/customutils.py
(Copyright 2019-2020, Soumick Chatterjee, Chompunuch Sarasaen & OvGU); it returns the kept size instead of a mask.
"""
import math

import numpy as np
import torch

from .base import Operator, register_operator
from .fft import fftc, ifftc, resize

MODES = ("sinc", "linear", "cubic", "bilinear", "trilinear")


def _voxels(start, stop, fine=1.0):
    return (np.arange(round(start * fine), round(stop * fine)) + 0.5) / fine - 0.5


def _kernel_matrix(kernel, centres, n, fine=1.0, reflect=False):
    """Rows: `kernel(x - centre)` over the n-voxel axis. What falls outside is folded back: replicate or reflect padding."""
    w = kernel(_voxels(-n, 2 * n, fine) - centres[:, None])
    return _fold(w, reflect)


def _fold(w, reflect=False):
    left, out, right = np.split(w, 3, axis=1)
    out = out.copy()
    if reflect:
        out += left[:, ::-1] + right[:, ::-1]
    else:
        out[:, 0] += left.sum(1)
        out[:, -1] += right.sum(1)
    return out / out.sum(1, keepdims=True)


def _linear(d):
    return np.maximum(0, 1 - np.abs(d))


def _cubic(d):
    """Keys' cubic convolution, a = -0.5."""
    d = np.abs(d)
    return np.where(d <= 1, (1.5 * d - 2.5) * d**2 + 1, np.where(d < 2, ((-0.5 * d + 2.5) * d - 4) * d + 2, 0))


def _dirichlet(centres, x, kept, period):
    """Keep the `kept` central frequencies of a signal with this period: FFT, centre crop, inverse FFT at `centres`."""
    k = np.arange(kept) - kept // 2
    return np.exp(2j * np.pi / period * np.outer(centres, k)) @ np.exp(-2j * np.pi / period * np.outer(k, x)) / len(x)


def _interpolation(mode, q, n):
    """From n samples to the positions `q`, in units of the sample index."""
    if mode == "sinc":  # the real part splits the unpaired Nyquist bin, like scipy.signal.resample
        return _dirichlet(q, np.arange(n), n, n).real
    return _kernel_matrix(_cubic if mode == "cubic" else _linear, q, n)


class Separable(Operator):
    """Base class. `axes` holds (matrix, step, offset) for each spatial axis; `config` rebuilds the operator in `refine`.

    The operators act on the last len(img_size) axes; axes before them (channels, time) pass through."""

    def _setup(self, img_size, fine, mode, axes, config):
        if mode not in MODES:
            raise ValueError(f"mode={mode!r} is not one of {MODES}")
        self.img_size, self.fine, self.mode, self._config = tuple(img_size), fine, mode, config
        self._refined = {}
        self.hr_size = tuple(w.shape[1] for w, _, _ in axes)
        self.lr_size = tuple(w.shape[0] for w, _, _ in axes)
        self.geometry = [(step, offset) for _, step, offset in axes]
        for i, (w, step, offset) in enumerate(axes):
            q = (_voxels(0, img_size[i], fine) - offset) / step
            # W^H / (W^H 1). Voxels that no LR sample sees (dropped slices, gaps between slices) are interpolated instead.
            back, seen = w.conj().T, w.sum(0).real
            covered = seen > 0.05 * w.shape[0] / w.shape[1]
            back = np.where(covered[:, None], back / np.where(covered, seen, 1)[:, None], _interpolation("linear", q, len(w)))
            self._store("forward", i, w)
            self._store("back", i, back)
            if mode in ("sinc", "linear", "cubic"):
                self._store("interp", i, _interpolation(mode, q, len(w)))

    def _store(self, name, i, w):
        identity = w.shape[0] == w.shape[1] and np.allclose(w, np.eye(len(w)), atol=1e-10)
        # float64 and not in the state dict: derived from the configuration, cast to the image's precision in `_apply`
        self.register_buffer(f"{name}{i}", None if identity else torch.from_numpy(w), persistent=False)

    def _apply_axes(self, name, x, size, adjoint=False):
        d = len(self.img_size)
        if tuple(x.shape[-d:]) != tuple(size):
            raise ValueError(f"{type(self).__name__} was built for {tuple(size)}, got {tuple(x.shape[-d:])}")
        real = not x.is_complex()
        if real and x.dtype != torch.float64:
            x = x.float()
        with torch.autocast(x.device.type, enabled=False):  # fp16 cannot hold HU to better than 1 HU
            for i in range(d):
                w = getattr(self, f"{name}{i}")
                if w is not None:
                    w = w.mH if adjoint else w
                    x = x.to(x.dtype.to_complex()) if w.is_complex() else x
                    x = torch.tensordot(x, w.to(x.dtype), ([i - d], [1])).movedim(-1, i - d)
        return x.real if real and x.is_complex() else x

    def A(self, x, **kwargs):
        return self._apply_axes("forward", x, self.hr_size)

    def A_adjoint(self, y, **kwargs):
        return self._apply_axes("forward", y, self.lr_size, adjoint=True)

    def backproject(self, y):
        """The adjoint divided by its response to a constant, so that backproject(A(constant)) = constant."""
        return self._apply_axes("back", y, self.lr_size)

    def init(self, y):
        """Interpolation to the HR grid. "bilinear"/"trilinear" are torch's, as in FTSuperResDynMRI: they take LR samples as
        centres of equal blocks, which shifts images of `sr-kspace` and `sr-image` by (factor - 1) / 2 voxels. The other
        modes use the true sample positions."""
        if self.mode in ("bilinear", "trilinear"):
            return resize(y, self.hr_size, self.mode)
        return self._apply_axes("interp", y, self.lr_size)

    def refine(self, factor):
        if factor not in self._refined:  # the simulator asks for it in every batch
            self._refined[factor] = type(self)(**{**self._config, "fine": self.fine * factor})
        return self._refined[factor].to(self._device_holder.device)

    def lr_affine(self, affine):
        """Affine of y given that of x, both 4x4 in the readers' file order: columns H, W, D for tensors (D, H, W) or (H, W)."""
        affine = np.array(affine, float)
        out = affine.copy()
        for column, (step, offset) in zip((1, 0, 2), reversed(self.geometry)):
            out[:3, column] *= step * self.fine
            out[:3, 3] += affine[:3, column] * ((offset + 0.5) * self.fine - 0.5)
        return out


def _per_axis(value, n, name):
    values = [float(v) for v in (value if isinstance(value, (list, tuple)) else [value] * n)]
    if len(values) != n or not all(v > 0 for v in values):
        raise ValueError(f"{name}={value!r} must be positive: one number, or one for each of the {n} axes")
    return values


def _check_fine(img_size, fine):
    if any(abs(n * fine - round(n * fine)) > 1e-6 for n in img_size):
        raise ValueError(f"fine={fine} does not give whole numbers of voxels for {tuple(img_size)}")


def centre_ratio_size(size, fraction):
    """Kept (n1, n2) of MRUnder's createCenterRatioMask: the largest centre with at most `fraction` of k-space."""
    if len(size) != 2 or not 0 < fraction <= 1:
        raise ValueError("`fraction` must be in (0, 1] and needs exactly two truncated axes")
    n1, n2 = size
    k1, k2, i = n1, n2, 0
    while k1 * k2 / (n1 * n2) > fraction:
        i += 1
        k1 = n1 - 2 * i
        k2 = n2 - 2 * int((n2 - round(k1 * (n2 / n1))) / 2)
    return k1, k2


@register_operator("sr-kspace")
class SRKSpace(Separable):
    """Low-resolution MRI: only the centre of k-space is acquired.

    Give one of `lr_size` (per truncated axis), `fraction` (of k-space, see `centre_ratio_size`) or `factor`.
    `axes`: truncated spatial axes, all by default; (-2, -1) for dynamic MRI. `zeropad=True` keeps the matrix size.
    `slice_step=s` keeps every s-th slice of (D, H, W), the `[..., ::2]` of the dynamic code, whose slice axis was last.

    Real x gives real y = Re(K x), and the adjoint is Re(K^H y): exact. A constant keeps its value.
    `legacy_scale=True` reproduces performUndersampling followed by abs(): N/M times too bright when the matrix shrinks,
    and the magnitude of the complex result. A is then not linear; A_adjoint is the adjoint of its part before the
    magnitude, `init` keeps the legacy brightness, `backproject` removes it.
    """

    def __init__(self, img_size, lr_size=None, fraction=None, factor=None, axes=None, zeropad=False, slice_step=1,
                 legacy_scale=False, mode="sinc", fine=1.0):
        super().__init__()
        config = dict(img_size=img_size, lr_size=lr_size, fraction=fraction, factor=factor, axes=axes, zeropad=zeropad,
                      slice_step=slice_step, legacy_scale=legacy_scale, mode=mode)
        d = len(img_size)
        axes = sorted(a % d for a in (range(d) if axes is None else axes))
        full = [img_size[a] for a in axes]
        if sum(v is not None for v in (lr_size, fraction, factor)) != 1:
            raise ValueError("give exactly one of lr_size, fraction and factor")
        if factor is not None:
            lr_size = [round(n / f) for n, f in zip(full, _per_axis(factor, len(axes), "factor"))]
        elif fraction is not None:
            lr_size = centre_ratio_size(full, fraction)
        if len(lr_size) != len(axes) or not all(1 <= m <= n for m, n in zip(lr_size, full)):
            raise ValueError(f"cannot keep {tuple(lr_size)} of the {tuple(full)} k-space samples of axes {axes}")
        if slice_step != 1 and (d != 3 or 0 in axes or slice_step != int(slice_step) or slice_step < 1):
            raise ValueError("slice_step is a whole number, for (D, H, W) images whose axis D is not truncated")
        _check_fine(img_size, fine)
        kept = dict(zip(axes, lr_size))
        built = []
        for a, n in enumerate(img_size):
            if a in kept:
                m = kept[a]
                step, offset = (1, 0) if zeropad else (n / m, n // 2 - m // 2 * n / m)
                centres = offset + step * np.arange(n if zeropad else m)
                built.append((_dirichlet(centres, _voxels(0, n, fine), m, n), step, offset))
            else:
                step = slice_step if a == 0 else 1
                built.append((_kernel_matrix(_box_voxel(fine), np.arange(0, n, step), n, fine), step, 0))
        self.legacy_scale = legacy_scale
        self.gain = math.prod(full) / math.prod(lr_size) if legacy_scale and not zeropad else 1.0
        self._setup(img_size, fine, mode, built, config)

    def A(self, x, **kwargs):
        if not self.legacy_scale:
            return super().A(x)
        return self.gain * super().A(x + 0j).abs()

    def A_adjoint(self, y, **kwargs):
        return self.gain * super().A_adjoint(y)

    def backproject(self, y):
        return super().backproject(y) / self.gain


@register_operator("sr-image")
class SRImage(Separable):
    """Anti-aliased linear resampling to voxels `factor` times larger (number or one per axis, non-integer allowed).

    The degradation of Beyond Nyquist (superres/training/Preprocess.py), which calls fslpy's resampleToPixdims. Known from
    the notes on the fslpy 3.29.1 source: linear interpolation, smoothing only on downsampled axes, origin="centre".
    From memory, NOT checked against fslpy: the LR matrix is round(n / factor), so the true step is n / round(n / factor);
    sigma = 0.425 * step voxels where step >= 1.1, else no smoothing; scipy's gaussian_filter (reflect, cut at 4 sigma) and
    affine_transform; origin="centre" aligns the centres of the first voxels. The matrices equal those scipy calls (tested).
    """

    def __init__(self, img_size, factor, mode="sinc", fine=1.0):
        super().__init__()
        _check_fine(img_size, fine)
        axes = []
        for n, f in zip(img_size, _per_axis(factor, len(img_size), "factor")):
            m = round(n / f)
            if f < 1 or m < 1:
                raise ValueError(f"cannot resample {n} voxels by a factor of {f}")
            step = n / m
            smooth = _truncated_gaussian(0.425 * step) if step >= 1.1 else _box_voxel(fine)
            w = _kernel_matrix(smooth, np.arange(n), n, fine, reflect=True)
            axes.append((_kernel_matrix(_linear, step * np.arange(m), n) @ w, step, 0))
        self._setup(img_size, fine, mode, axes, dict(img_size=img_size, factor=factor, mode=mode))


def _truncated_gaussian(sigma):
    return lambda d: np.exp(-0.5 * (d / sigma) ** 2) * (np.abs(d) <= int(4 * sigma + 0.5))


def _profile(z, s, fine):
    """Piecewise linear sensitivity `s` at offsets `z` (in voxels), integrated over each voxel."""
    z, s = np.asarray(z, float), np.asarray(s, float)
    area = np.concatenate([[0], np.cumsum(np.diff(z) * (s[1:] + s[:-1]) / 2)])

    def cumulative(x):
        x = np.clip(x, z[0], z[-1])
        k = np.clip(np.searchsorted(z, x, "right") - 1, 0, len(z) - 2)
        return area[k] + (x - z[k]) * (s[k] + np.interp(x, z, s)) / 2

    return lambda d: cumulative(d + 0.5 / fine) - cumulative(d - 0.5 / fine)


def _box_voxel(fine):
    """One HR voxel wide: the identity on the HR grid, the mean of the sub-voxels on a finer one."""
    return _profile([-0.5, 0.5], [1, 1], fine)


def _slice_profile(shape, fwhm, fine):
    if shape == "box":
        return _profile([-fwhm / 2, fwhm / 2], [1, 1], fine)
    if shape == "trapezoid":
        return _profile([-0.75 * fwhm, -0.25 * fwhm, 0.25 * fwhm, 0.75 * fwhm], [0, 1, 1, 0], fine)
    if shape == "gaussian":
        z = np.linspace(-2.5 * fwhm, 2.5 * fwhm, 1001)
        return _profile(z, 2.0 ** (-((2 * z / fwhm) ** 2)), fine)
    raise ValueError(f"slice_profile={shape!r} is not box, trapezoid, gaussian or [offsets in mm, sensitivities]")


def _mtf(blur):
    """MTF as a function of frequency in cycles/mm, from {"fwhm": mm}, {"mtf50": f}, {"mtf10": f} or {"curve": [f, MTF]}."""
    (kind, value), = blur.items()
    if kind == "curve":
        f, t = np.asarray(value, float)
        if f[0] != 0 or (np.diff(f) <= 0).any() or t[0] <= 0:
            raise ValueError("an MTF curve starts at frequency 0 and has increasing frequencies")
        return lambda x: np.interp(x, f, t, right=0)
    if kind not in ("fwhm", "mtf50", "mtf10"):
        raise ValueError(f"blur={blur!r} must have one key: fwhm, mtf50, mtf10 or curve")
    value, = _per_axis(value, 1, kind)
    if kind == "fwhm":
        sigma = value / math.sqrt(8 * math.log(2))
    else:
        sigma = math.sqrt(-math.log(int(kind[3:]) / 100) / 2) / (math.pi * value)
    return lambda x: np.exp(-2 * (np.pi * sigma * x) ** 2)


def _mtf_matrix(mtf, spacing, centres, n, fine):
    """Kernel = inverse Fourier transform of the MTF up to the Nyquist frequency of the grid, so the MTF is met exactly."""
    u = np.linspace(0, 0.5 * fine, round(2 * n * fine) + 1)  # cycles per voxel; fine enough for distances up to 2 n
    t = mtf(u / spacing)
    t[[0, -1]] /= 2
    x = _voxels(-n, 2 * n, fine)
    return _fold(((np.exp(2j * np.pi * np.outer(centres, u)) * t) @ np.exp(-2j * np.pi * np.outer(u, x))).real)


def _ct_axes(img_size, spacing, fine=1.0, slice_fwhm=None, slice_profile="box", slice_increment=None, slice_axis=-3,
             blur=None, factor=1.0):
    """(matrix, step, offset) per axis; the arguments are documented in `SRCT`."""
    d = len(img_size)
    spacing = _per_axis(spacing, d, "spacing")
    inplane = [a for a in range(-d, 0) if a != slice_axis]
    factors = dict(zip(inplane, _per_axis(factor, len(inplane), "factor")))
    measured = not isinstance(slice_profile, str)
    if len(inplane) == d and (measured or slice_fwhm or slice_increment):
        raise ValueError(f"slice thickening needs the slice axis {slice_axis}, but the image has {d} axes")
    if measured and (slice_fwhm or not slice_increment):
        raise ValueError("a measured slice_profile has its own width: give slice_increment and no slice_fwhm")
    _check_fine(img_size, fine)
    axes = []
    for a, n, mm in zip(range(-d, 0), img_size, spacing):
        if a == slice_axis:
            width, = _per_axis(slice_fwhm or slice_increment or mm, 1, "slice_fwhm")
            step = _per_axis(slice_increment or width, 1, "slice_increment")[0] / mm
        else:
            step = factors[a]
        m = math.floor(n / step + 1e-6)
        if step < 1 - 1e-6 or m < 1:
            raise ValueError(f"cannot take samples {step} voxels apart from {n} voxels (axis {a})")
        offset = (n - 1 - (m - 1) * step) / 2
        centres = offset + step * np.arange(m)
        if a != slice_axis:
            w = (_mtf_matrix(_mtf(blur), mm, centres, n, fine) if blur else
                 _kernel_matrix(_box_voxel(fine), centres, n, fine))
        elif measured:
            z, s = np.asarray(slice_profile, float)
            if (np.diff(z) <= 0).any() or (s < 0).any() or not s.any():
                raise ValueError("slice_profile needs increasing offsets and sensitivities >= 0, not all zero")
            w = _kernel_matrix(_profile(z / mm, s, fine), centres, n, fine)
        else:
            w = _kernel_matrix(_slice_profile(slice_profile, width / mm, fine), centres, n, fine)
        axes.append((w, step, offset))
    return axes


@register_operator("sr-ct")
class SRCT(Separable):
    """Thick-slice, blurred, coarser CT from a thin, sharp one, in image space and HU. Lengths in mm.

    spacing: of the HR voxels, per axis.
    slice_fwhm, slice_profile: slice sensitivity profile, "box", "gaussian", "trapezoid" (ramps half as wide as the FWHM)
        or measured as [offsets in mm, sensitivities]. It is integrated over each HR voxel.
    slice_increment: distance between slices; equal to slice_fwhm (contiguous slices) if not given, and vice versa.
    slice_axis: -3 of (D, H, W). Use -2 or -1 for 2D coronal or sagittal images; a 2D axial image has none.
    blur: in-plane, {"fwhm": mm} for a Gaussian, {"mtf50": f} or {"mtf10": f} for the Gaussian with that frequency in
        cycles/mm (lp/cm divided by 10), or {"curve": [frequencies, MTF]}, zero beyond the last frequency.
    factor: in-plane decimation, a number or one per in-plane axis. Without blur, samples between voxels average the two.

    The LR grid is centred in the HR volume and has floor(extent / step) samples; beyond the volume the edge is replicated.
    shortcut: a measured radial MTF is applied along each axis, which is exact for Gaussians only; use a 2D filter if the
    diagonal response of a sharp kernel matters.
    """

    def __init__(self, img_size, spacing, mode="linear", fine=1.0, **degradation):
        super().__init__()
        self._setup(img_size, fine, mode, _ct_axes(img_size, spacing, fine, **degradation),
                    dict(img_size=img_size, spacing=spacing, mode=mode, **degradation))


@register_operator("sr-ct-fourier")
class SRCTFourier(Separable):
    """`sr-ct` measured in the Fourier domain, for Fourier primal-dual networks: real HU image x, complex dual y_F.

        y_F = F P U y = F P U A x

    A is the `sr-ct` operator (same arguments), U the interpolation of the LR image to the HR grid, P replicate padding and
    F the centred orthonormal FFT over all spatial axes, computed on the fly: this is not acquired data. U A is a blur plus
    aliasing. Away from the borders, A multiplies the spectrum by the slice profile's and the in-plane MTF, and U by the
    interpolation kernel's. Without decimation y_F(k) = MTF(k) (F P x)(k), a diagonal low-pass; decimation adds the aliases,
    weak when the blur comes before them, hence "near-diagonal". P keeps the two ends of a short z-extent from blurring
    into each other through the periodicity of F.

    P U A is again one real matrix T per axis, so y_F = F T x, A_adjoint = T^T F^H (complex, the adjoint on complex images),
    and for networks, where x is real, `backproject` = Re of it divided by T^T 1, `init` = Re F^H y_F without the padding.

    `encode(y)` turns an LR image into y_F. `pad`: voxels added at each end of the slice axis, or a list with one number
    for each spatial axis. `lr_affine` is the affine of the padded grid.
    """

    def __init__(self, img_size, spacing, pad=8, mode="linear", fine=1.0, **degradation):
        super().__init__()
        d = len(img_size)
        if mode not in ("sinc", "linear", "cubic"):
            raise ValueError(f"mode={mode!r} is not sinc, linear or cubic")
        pads = pad if isinstance(pad, (list, tuple)) else [
            pad if a == degradation.get("slice_axis", -3) else 0 for a in range(-d, 0)]
        if len(pads) != d or any(p != int(p) or p < 0 for p in pads):
            raise ValueError(f"pad={pad!r} must be a whole number, or one for each of the {d} axes")
        self.dims = tuple(range(-d, 0))
        ct = _ct_axes(img_size, spacing, fine, **degradation)
        self.lr_image_size = tuple(len(w) for w, _, _ in ct)
        axes = []
        for i, (n, p, (w, step, offset)) in enumerate(zip(img_size, pads, ct)):
            inside = np.clip(np.arange(-p, n + p), 0, n - 1)
            up = _interpolation(mode, (np.arange(n) - offset) / step, len(w))[inside]
            self._store("encode", i, up)
            axes.append((up @ w, 1, -p))
        # "linear" here only cuts the padding off again: the interpolation is already in y_F
        self._setup(img_size, fine, "linear", axes,
                    dict(img_size=img_size, spacing=spacing, pad=pad, mode=mode, **degradation))

    def encode(self, y):
        return fftc(self._apply_axes("encode", y, self.lr_image_size), self.dims)

    def A(self, x, **kwargs):
        return fftc(super().A(x), self.dims)

    def A_adjoint(self, y, **kwargs):
        return super().A_adjoint(ifftc(y, self.dims))

    def backproject(self, y):
        return super().backproject(ifftc(y, self.dims).real)

    def init(self, y):
        return super().init(ifftc(y, self.dims).real)
