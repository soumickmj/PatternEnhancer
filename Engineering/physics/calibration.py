"""Image-space CT noise, and the degradation of a recipe estimated from measurements instead of guessed.

The output of `calibrate_pair` goes into a recipe as it is: {"physics": {...}, "noise": {...}} for `model:`.

All widths are relative: they turn the sharp (photon-counting) image into the blurred one, not a perfect object into it.
"""
import numpy as np
import torch

from patternenhancer.Engineering.metrics import mtf_from_disc, nps_radial

from .sr import _kernel_matrix, _mtf, _mtf_matrix, _slice_profile

PROFILES = ("box", "trapezoid", "gaussian")


def _radius(h, w, pixel_mm):
    return np.hypot(*np.meshgrid(np.fft.fftfreq(h, pixel_mm[0]), np.fft.fftfreq(w, pixel_mm[1]), indexing="ij"))


def ct_image_noise(y, mask, generator, sigma, pixel_mm=1.0, nps=None):
    """Adds Gaussian noise to a CT image (B, C, [D,] H, W) in HU, correlated in the plane.

    The noise type `ct-image` of Engineering/simulate/noise.py. `mask` is for k-space and not used.

    sigma: standard deviation in HU.
    pixel_mm: in-plane pixel size of `y`, the low-resolution image.
    nps: shape of the radial noise power spectrum; its scale does not matter. None is white noise; {"peak": f} is the ramp
        times a Gaussian with its maximum at f cycles/mm, the form of filtered back-projection; [frequencies, values] is a
        measured one, zero beyond its last frequency.
    shortcut: stationary noise, independent from slice to slice. Real noise grows towards the centre of the body and is
    correlated between overlapping slices; use measured pairs if that matters.
    """
    if y.is_complex():
        raise ValueError("ct-image noise belongs on the low-resolution image, not on its Fourier transform")
    noise = torch.randn(y.shape, device=y.device, generator=generator)
    if nps is not None:
        h, w = y.shape[-2:]
        f = _radius(h, w, np.broadcast_to(pixel_mm, 2))
        if isinstance(nps, dict):
            (kind, peak), = nps.items()
            if kind != "peak" or not peak > 0:
                raise ValueError(f'nps={nps!r} is not {{"peak": cycles/mm}}')
            power = f * np.exp(-0.5 * (f / peak) ** 2)
        else:
            power = np.interp(f, *np.asarray(nps, float), right=0)
        if (power < 0).any() or not power.any():
            raise ValueError("the noise power spectrum must be positive somewhere below the Nyquist frequency of this image")
        gain = torch.from_numpy(np.sqrt(power / power.mean())).to(noise)
        noise = torch.fft.ifft2(torch.fft.fft2(noise) * gain).real
    return y + sigma * noise.to(y.dtype)


def measure_noise(roi, pixel_mm):
    """{"sigma": HU, "pixel_mm": ..., "nps": [frequencies, HU^2 mm^2]} of a homogeneous region (slices, h, w)."""
    roi = np.asarray(roi, float)
    detrended = roi - roi.mean((-2, -1), keepdims=True)
    f, nps = nps_radial(roi, pixel_mm)
    return {"sigma": float(detrended.std()), "pixel_mm": np.broadcast_to(pixel_mm, 2).tolist(),
            "nps": [f.tolist(), nps.tolist()]}


def fwhm_from_disc(image, pixel_mm):
    """FWHM in mm of the Gaussian blur whose MTF fits that of a uniform disc in a phantom slice (2D image).

    The blur between two scanners is sqrt(fwhm_low ** 2 - fwhm_high ** 2).
    """
    image = np.asarray(image, float)
    radius = np.sqrt((image > (image.max() + image.min()) / 2).sum() / np.pi) * pixel_mm
    fwhm = 0.0
    for _ in range(3):  # the edge profile is windowed: a window not much wider than the blur makes it look sharper
        f, mtf = mtf_from_disc(image, pixel_mm, half_width_mm=min(max(8 * pixel_mm, 6 * fwhm), 0.9 * radius))
        end = int(np.argmax(mtf < 0.1)) or len(mtf)  # beyond, it is noise
        a, b = 2 * (np.pi * f[1:end]) ** 2, -np.log(mtf[1:end])
        fwhm = float(np.sqrt(8 * np.log(2) * max((a @ b) / (a @ a), 0)))
    return fwhm


def slice_width(profile, step_mm):
    """FWHM in mm of a slice sensitivity profile: mean HU per slice over a thin foil or bead, sampled every `step_mm`."""
    p = np.asarray(profile, float)
    p = p - np.median(p)
    top = int(p.argmax())
    above = p >= p[top] / 2
    first = top - int(np.argmin(above[top::-1])) + 1
    last = top + int(np.argmin(above[top:])) - 1
    if above[top::-1].all() or above[top:].all():
        raise ValueError("the profile does not fall to half of its maximum on both sides")

    def crossing(inside, outside):
        return inside + (outside - inside) * (p[inside] - p[top] / 2) / (p[inside] - p[outside])

    return float((crossing(last, last + 1) - crossing(first, first - 1)) * step_mm)


def _grid(high, low):
    """Step and offset of the low-resolution samples in high-resolution voxels, per axis (D, H, W)."""
    to_high = np.linalg.inv(np.asarray(high.affine, float)) @ np.asarray(low.affine, float)
    steps = np.diag(to_high)[:3]
    if np.abs(to_high[:3, :3] - np.diag(steps)).max() > 0.01 or (steps < 0.99).any():
        raise ValueError("the two volumes must have parallel axes, and the first one the smaller voxels: resample one of them")
    return [(round(float(steps[a]), 4), float(to_high[a, 3])) for a in (2, 0, 1)]  # DICOM keeps a few digits


def _degrade(x, grid, low_shape, spacing, profile, slice_fwhm, blur_fwhm):
    """`sr-ct` with its own kernels, but with the slices where they really are instead of centred in the volume."""
    for axis, ((step, offset), m, n, mm) in enumerate(zip(grid, low_shape, x.shape, spacing)):
        centres = offset + step * np.arange(m)
        w = (_kernel_matrix(_slice_profile(profile, slice_fwhm / mm, 1), centres, n) if axis == 0 else
             _mtf_matrix(_mtf({"fwhm": blur_fwhm}), mm, centres, n, 1))
        x = np.moveaxis(np.tensordot(x, w, ([axis], [1])), -1, axis)
    return x


def calibrate_pair(high, low, noise_roi=None, profiles=PROFILES):
    """Degradation that turns the Volume `high` into `low`: thin and thick slices of one scan, or registered scans of one
    object on two scanners. Least squares over the FWHM of the slice profile and of the in-plane blur, for each profile shape.

    noise_roi: ((d0, d1), (h0, h1), (w0, w1)) of a homogeneous region in voxels of `low`. Its noise spectrum minus what is
        left there of the noise of `high` is the noise to add.
    Returns (block, report): the `physics` and `noise` entries of a recipe, without `img_size`, and the quality of the fit.
    shortcut: the volumes must fit into memory several times; give a region with structure, not the whole scan.
    """
    from scipy.optimize import least_squares

    grid = _grid(high, low)
    x, y = high.data.double().numpy(), low.data.double().numpy()
    # only samples whose kernels stay inside `high`
    inside = []
    for axis, ((step, offset), m, n) in enumerate(zip(grid, y.shape, x.shape)):
        centre, margin = offset + step * np.arange(m), 2 * step if axis == 0 else 4
        keep = np.flatnonzero((centre >= margin) & (centre <= n - 1 - margin))
        if len(keep) < 3:
            raise ValueError(f"the volumes overlap in only {len(keep)} usable samples along axis {axis}")
        inside.append(slice(keep[0], keep[-1] + 1))
    inside = tuple(inside)
    if y[inside].std() == 0:
        raise ValueError("the low-resolution volume is constant where the two overlap")

    increment = grid[0][0] * high.spacing[0]
    start, bounds = [increment, high.spacing[1]], ([0.3 * high.spacing[0], 0.1 * high.spacing[1]],
                                                    [4 * increment, 10 * max(low.spacing[1:])])
    fits = {}
    for profile in profiles:
        def misfit(p, profile=profile):
            return (_degrade(x, grid, y.shape, high.spacing, profile, *p) - y)[inside].ravel()

        fits[profile] = least_squares(misfit, start, bounds=bounds, x_scale=start, diff_step=1e-2)
    best = min(fits, key=lambda k: fits[k].cost)
    slice_fwhm, blur_fwhm = (float(v) for v in fits[best].x)
    rms = {k: float(np.sqrt(2 * f.cost / f.fun.size)) for k, f in fits.items()}
    block = {"physics": {"type": "sr-ct", "spacing": [float(s) for s in high.spacing], "slice_profile": best,
                         "slice_fwhm": slice_fwhm, "slice_increment": increment, "blur": {"fwhm": blur_fwhm},
                         "factor": [step for step, _ in grid[1:]]}}
    report = {"rms_hu": rms, "at_bound": bool(any(fits[best].active_mask))}
    if noise_roi:
        roi = tuple(slice(*r) for r in noise_roi)
        simulated = _degrade(x, grid, y.shape, high.spacing, best, slice_fwhm, blur_fwhm)
        real, left = (measure_noise(v[roi], low.spacing[1:]) for v in (y, simulated))
        missing = np.maximum(np.subtract(real["nps"][1], left["nps"][1]), 0)
        sigma = np.sqrt(max(real["sigma"] ** 2 - left["sigma"] ** 2, 0))
        report |= {"noise_low_hu": real["sigma"], "noise_left_of_high_hu": left["sigma"]}
        if sigma > 0:
            block["noise"] = {**real, "type": "ct-image", "sigma": float(sigma), "nps": [real["nps"][0], missing.tolist()]}
    return block, report
