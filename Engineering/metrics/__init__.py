"""The one metric module. Functions take numpy arrays or torch tensors and an explicit `data_range`.

Fixed SSIM definition for new benchmarks: gaussian window 11, sigma 1.5, population covariance, K1=0.01, K2=0.03,
borders of 5 voxels cropped (skimage `structural_similarity` with those arguments), 3D over the whole volume or 2D per
slice and averaged. `ssim_legacy` reproduces the older definitions the papers used (Cargo/reproduction.yaml).
"""
import numpy as np
import torch
from scipy.signal.windows import tukey
from skimage.metrics import structural_similarity

SSIM_DEFINITION = ("SSIM: gaussian window 11, sigma 1.5, K1=0.01, K2=0.03, population covariance, 5-voxel border cropped; "
                   "mean over the volume (3d) or over 2D slices along the first axis (slice); data_range given explicitly")
DEFINITIONS = {
    "ssim": SSIM_DEFINITION,
    "psnr": "10 log10(data_range^2 / MSE)",
    "rmse": "sqrt(mean((pred - gt)^2)), in the unit of the data (HU for CT)",
    "nrmse": "RMSE / data_range",
    "uqi": "universal quality index of Wang and Bovik, one global window (not the sliding 8x8 of sewar)",
    "mag_ssim": "ssim of the magnitudes",
    "phase_rmse": "RMS of angle(pred * conj(gt)) in radians, inside the magnitude mask",
    "phase_ssim": "mean of ssim(cos phase) and ssim(sin phase), data_range 2 (invariant to phase wrapping); "
                  "mean of the SSIM map inside the magnitude mask",
}


def _np(x):
    x = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    return x if np.iscomplexobj(x) else x.astype(np.float64)


def _pair(pred, gt):
    pred, gt = _np(pred), _np(gt)
    if pred.shape != gt.shape:
        raise ValueError(f"shapes differ: {pred.shape} and {gt.shape}")
    return pred, gt


def _ssim_map(pred, gt, data_range, mode):
    if mode not in ("3d", "slice"):
        raise ValueError("mode is '3d' or 'slice'")
    kwargs = dict(data_range=data_range, gaussian_weights=True, sigma=1.5, win_size=11, use_sample_covariance=False,
                  full=True)
    if mode == "slice" and pred.ndim == 3:
        return np.stack([structural_similarity(p, g, **kwargs)[1] for p, g in zip(pred, gt)])
    return structural_similarity(pred, gt, **kwargs)[1]


def ssim(pred, gt, data_range, mode="3d", mask=None):
    """Mean SSIM (see `SSIM_DEFINITION`); with `mask`, the mean of the SSIM map over the voxels where mask is true."""
    pred, gt = _pair(pred, gt)
    ssim_map = _ssim_map(pred, gt, data_range, mode)
    if mask is None:  # skimage crops the borders of the map before it averages: do the same
        spatial = 3 if mode == "3d" and ssim_map.ndim == 3 else 2
        return float(ssim_map[(slice(None),) * (ssim_map.ndim - spatial) + (slice(5, -5),) * spatial].mean())
    return float(ssim_map[_np(mask).astype(bool)].mean())


def rmse(pred, gt, mask=None):
    pred, gt = _pair(pred, gt)
    d = (pred - gt) if mask is None else (pred - gt)[_np(mask).astype(bool)]
    return float(np.sqrt(np.mean(np.abs(d) ** 2)))


def nrmse(pred, gt, data_range, mask=None):
    return rmse(pred, gt, mask) / data_range


def psnr(pred, gt, data_range, mask=None):
    return float(10 * np.log10(data_range ** 2 / rmse(pred, gt, mask) ** 2))


def uqi(pred, gt):
    pred, gt = _pair(pred, gt)
    mp, mg = pred.mean(), gt.mean()
    cov = ((pred - mp) * (gt - mg)).mean()
    return float(4 * cov * mp * mg / ((pred.var() + gt.var()) * (mp ** 2 + mg ** 2)))


def magnitude_metrics(pred, gt, data_range, mode="3d"):
    p, g = np.abs(_np(pred)), np.abs(_np(gt))
    return {"mag_ssim": ssim(p, g, data_range, mode), "mag_psnr": psnr(p, g, data_range), "mag_rmse": rmse(p, g)}


def phase_metrics(pred, gt, mask, mode="3d"):
    """Phase RMSE (radians, wrapped difference) and phase SSIM inside `mask` (typically gt magnitude > threshold)."""
    pred, gt = _pair(pred, gt)
    mask = _np(mask).astype(bool)
    wrapped = np.angle(pred * np.conj(gt))
    pp, pg = np.angle(pred), np.angle(gt)
    maps = [_ssim_map(f(pp), f(pg), 2.0, mode) for f in (np.cos, np.sin)]
    return {"phase_rmse": float(np.sqrt(np.mean(wrapped[mask] ** 2))),
            "phase_ssim": float(np.mean([m[mask].mean() for m in maps]))}


def roi_metrics(pred, gt, labels, data_range):
    """{label: {rmse, nrmse, bias, mae, n}} for every non-zero label of the integer mask."""
    pred, gt, labels = *_pair(pred, gt), _np(labels).astype(int)
    out = {}
    for label in np.unique(labels[labels != 0]):
        d = (pred - gt)[labels == label]
        out[int(label)] = {"rmse": float(np.sqrt(np.mean(d ** 2))), "nrmse": float(np.sqrt(np.mean(d ** 2)) / data_range),
                           "bias": float(d.mean()), "mae": float(np.abs(d).mean()), "n": int(d.size)}
    return out


def hu_accuracy(image, labels, nominal):
    """HU accuracy per ROI: {label: {mean, sd, bias}} against the nominal HU of each label ({label: HU})."""
    image, labels = _np(image), _np(labels).astype(int)
    return {k: {"mean": float(image[labels == k].mean()), "sd": float(image[labels == k].std()),
                "bias": float(image[labels == k].mean() - hu)} for k, hu in nominal.items()}


def nps_2d(rois, pixel_mm):
    """Noise power spectrum of homogeneous ROIs (N, h, w), HU^2 mm^2, mean removed per ROI.

    Returns (nps (h, w) unshifted, fy, fx in 1/mm). With population variance, sum(nps) * df_x * df_y equals the variance.
    """
    rois = _np(rois)
    if rois.ndim == 2:
        rois = rois[None]
    n, h, w = rois.shape
    dy, dx = (pixel_mm, pixel_mm) if np.isscalar(pixel_mm) else pixel_mm
    spectra = np.abs(np.fft.fft2(rois - rois.mean(axis=(1, 2), keepdims=True))) ** 2
    return spectra.mean(0) * dx * dy / (h * w), np.fft.fftfreq(h, dy), np.fft.fftfreq(w, dx)


def nps_radial(rois, pixel_mm):
    """(frequency 1/mm, NPS HU^2 mm^2): the 2D NPS averaged over rings of one frequency step."""
    nps, fy, fx = nps_2d(rois, pixel_mm)
    radius = np.hypot(*np.meshgrid(fy, fx, indexing="ij"))
    step = min(fy[1], fx[1])
    ring = np.rint(radius / step).astype(int)
    counts = np.bincount(ring.ravel())
    return np.arange(len(counts)) * step, np.bincount(ring.ravel(), nps.ravel()) / counts


def mtf_from_edge(esf, pixel_mm):
    """(frequency 1/mm, MTF) from an edge spread function sampled every `pixel_mm`: derivative, FFT, normalised to 1 at 0.

    The profile should reach at least 1.5 times the FWHM of the blur beyond the edge on both sides."""
    lsf = np.diff(_np(esf))  # between the samples; np.gradient would blur it over two
    # the ends of a profile are noise, not signal; a Hann window would also narrow the peak, and the MTF would look too high
    lsf = lsf * tukey(len(lsf), 0.5)
    mtf = np.abs(np.fft.rfft(lsf))
    f = np.fft.rfftfreq(len(lsf), pixel_mm)
    return f, mtf / mtf[0] / np.sinc(f * pixel_mm)  # the difference of two neighbours averages over their distance


def mtf_from_disc(image, pixel_mm, oversample=4, half_width_mm=None):
    """MTF from a uniform disc on a uniform background (2D image). The edge profile is the radial profile about the
    centroid of the disc, binned at `pixel_mm / oversample`, over `half_width_mm` (default 8 pixels) either side of the edge, at
    most the radius of the disc.
    """
    image = _np(image)
    mask = image > (image.max() + image.min()) / 2
    yy, xx = np.indices(image.shape)
    cy, cx = yy[mask].mean(), xx[mask].mean()
    radius_mm = np.hypot(yy - cy, xx - cx) * pixel_mm
    edge = np.sqrt(mask.sum() / np.pi) * pixel_mm
    half = min(half_width_mm or 8 * pixel_mm, edge)  # there is nothing on the other side of the centre
    step = pixel_mm / oversample
    bins = np.rint((radius_mm - (edge - half)) / step).astype(int)
    keep = (bins >= 0) & (bins < int(2 * half / step))
    counts = np.bincount(bins[keep])
    filled = np.flatnonzero(counts)  # near the centre some bins have no pixel
    esf = np.interp(np.arange(len(counts)), filled, (np.bincount(bins[keep], image[keep])[filled] / counts[filled]))
    f, mtf = mtf_from_edge(esf, step)
    return f, mtf / np.sinc(f * step)  # a bin averages over its width


# --- the original definitions of the papers ---

LEGACY_SSIM = {
    "ncc1701": "NCC1701 utilities.py:68 calc_metircs: skimage defaults (uniform 7), data_range=1, 3D on the volume",
    "ncc1701-median": "NCC1701 utilities.py:53 getSSIM: skimage defaults (uniform 7), data_range given, per 2D image of "
                      "(B, C, H, W), median",
    "pdunet": "pd-unet-mri utilities/save_recons.py:71: skimage defaults (uniform 7), data_range = ptp of the prediction, "
              "last axis as channels (the removed multichannel=True)",
    "conebeam": "pd-unet-conebeam utils.py:22: prediction and truth divided by a percentile and clamped to [0, 1], "
                "gaussian_weights=True (win 7, sigma 1.5, sample covariance), channel_axis=0, data_range=1",
    "superres": "superres training/Evaluation.py:130: skimage defaults (uniform 7), data_range = ptp of the truth",
}


def ssim_legacy(definition, pred, gt, data_range=1, percentile=None):
    """SSIM as an original repository computed it; see `LEGACY_SSIM` for the definitions.

    pred, gt: a volume (D, H, W), except 'ncc1701-median' (B, C, H, W) and 'conebeam' (C, H, W) (`percentile` required).
    """
    pred, gt = _pair(pred, gt)
    if definition == "ncc1701":
        return structural_similarity(gt, pred, data_range=1)
    if definition == "ncc1701-median":
        return float(np.median([structural_similarity(g, p, data_range=data_range) for gb, pb in zip(gt, pred)
                                for g, p in zip(gb, pb)]))
    if definition == "pdunet":
        return structural_similarity(gt, pred, data_range=np.ptp(pred), channel_axis=-1)
    if definition == "conebeam":
        p, g = (np.clip(a / percentile, 0, 1) for a in (pred, gt))
        return structural_similarity(p, g, gaussian_weights=True, channel_axis=0, data_range=1.0)
    if definition == "superres":
        return structural_similarity(gt, pred, data_range=np.ptp(gt))
    raise ValueError(f"unknown definition {definition!r}; known: {', '.join(LEGACY_SSIM)}")


