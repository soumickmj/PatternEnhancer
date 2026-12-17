import numpy as np
import pytest
import torch
from scipy.special import erf
from skimage.metrics import structural_similarity as sk_ssim

from patternenhancer.Engineering import metrics as M
from patternenhancer.Engineering.losses import build_loss

RNG = np.random.default_rng(0)


def smooth(shape, seed=0):
    from scipy.ndimage import gaussian_filter

    x = gaussian_filter(np.random.default_rng(seed).random(shape), 2)
    return (x - x.min()) / np.ptp(x)


def test_ssim_definition_against_plain_numpy():
    # independent implementation of the stated definition (11 taps, sigma 1.5, population covariance, 5-voxel border)
    a, b = smooth((40, 40)), smooth((40, 40), 1)
    g = np.exp(-((np.arange(11) - 5) ** 2) / (2 * 1.5 ** 2))
    g /= g.sum()

    def blur(x):
        from scipy.signal import convolve2d

        return convolve2d(x, np.outer(g, g), mode="valid")

    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma ** 2, blur(b * b) - mb ** 2, blur(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    expected = (((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))).mean()
    assert M.ssim(a, b, 1.0) == pytest.approx(expected, abs=1e-10)
    assert "sigma 1.5" in M.SSIM_DEFINITION and "window 11" in M.SSIM_DEFINITION


def test_ssim_properties():
    x = smooth((16, 24, 24))
    noisy = x + 0.1 * RNG.standard_normal(x.shape)
    assert M.ssim(x, x, 1.0) == pytest.approx(1.0)
    assert M.ssim(x, noisy, 1.0) < M.ssim(x, x + 0.02 * RNG.standard_normal(x.shape), 1.0) < 1
    assert M.ssim(x, noisy, 1.0) != pytest.approx(M.ssim(x, noisy, 4.0), abs=1e-3)  # data_range is used
    assert M.ssim(torch.tensor(x), torch.tensor(noisy), 1.0) == pytest.approx(M.ssim(x, noisy, 1.0))
    assert M.ssim(x, noisy, 1.0, "slice") != pytest.approx(M.ssim(x, noisy, 1.0, "3d"), abs=1e-4)


def test_ssim_mask_selects_voxels():
    x = smooth((30, 30))
    bad = x.copy()
    bad[:, 15:] += 0.3 * RNG.standard_normal((30, 15))
    left = np.zeros_like(x, bool)
    left[:, :10] = True
    assert M.ssim(x, bad, 1.0, mask=left) > 0.99 > M.ssim(x, bad, 1.0)


def test_pixel_metrics_analytic():
    gt = np.zeros((4, 4))
    pred = np.full((4, 4), 0.1)
    assert M.rmse(pred, gt) == pytest.approx(0.1)
    assert M.nrmse(pred, gt, 2.0) == pytest.approx(0.05)
    assert M.psnr(pred, gt, 1.0) == pytest.approx(20.0)
    with pytest.raises(ValueError):
        M.rmse(np.zeros(3), np.zeros(4))


def test_uqi_is_one_for_identical_and_drops_with_bias():
    x = RNG.random((8, 8)) + 1
    assert M.uqi(x, x) == pytest.approx(1)
    assert M.uqi(x, x + 1) < 0.9


def test_phase_metrics_wrapped_and_masked():
    gt = np.exp(1j * RNG.uniform(3.0, 3.14, (20, 20))) * 2  # phases at the wrap
    pred = gt * np.exp(1j * 0.1)
    mask = np.ones((20, 20), bool)
    assert M.phase_metrics(pred, gt, mask)["phase_rmse"] == pytest.approx(0.1)
    pred[0, 0] = -gt[0, 0]  # outside the mask: ignored
    mask[0, 0] = False
    assert M.phase_metrics(pred, gt, mask)["phase_rmse"] == pytest.approx(0.1)
    same = M.phase_metrics(gt, gt, mask)
    assert same["phase_ssim"] == pytest.approx(1) and same["phase_rmse"] == pytest.approx(0, abs=1e-6)
    out = M.magnitude_metrics(gt * 1.5, gt, 4.0)
    assert out["mag_rmse"] == pytest.approx(np.abs(gt).mean() * 0.5)


def test_roi_and_hu_accuracy():
    gt = np.zeros((10, 10))
    labels = np.zeros((10, 10), int)
    labels[:5], labels[5:, :5] = 1, 2
    pred = gt + 3.0 * (labels == 1) - 4.0 * (labels == 2)
    roi = M.roi_metrics(pred, gt, labels, 100.0)
    assert roi[1]["rmse"] == pytest.approx(3) and roi[2]["bias"] == pytest.approx(-4) and roi[2]["n"] == 25
    assert roi[1]["nrmse"] == pytest.approx(0.03) and set(roi) == {1, 2}
    image = np.where(labels == 1, 52.0, 0) + np.where(labels == 2, 10.0, 0)
    hu = M.hu_accuracy(image, labels, {1: 50, 2: 10})
    assert hu[1]["bias"] == pytest.approx(2) and hu[2]["bias"] == pytest.approx(0) and hu[1]["sd"] == pytest.approx(0)


def test_nps_white_noise_integrates_to_variance():
    sigma, px = 20.0, (0.7, 0.5)
    rois = RNG.normal(100, sigma, (64, 32, 32))
    nps, fy, fx = M.nps_2d(rois, px)
    variance = (rois - rois.mean((1, 2), keepdims=True)).var(axis=(1, 2)).mean()  # population variance of the ROIs
    assert nps.sum() * fy[1] * fx[1] == pytest.approx(variance, rel=1e-9)
    assert variance == pytest.approx(sigma ** 2, rel=0.1)
    assert nps.mean() == pytest.approx(variance * px[0] * px[1], rel=1e-9)  # flat spectrum: sigma^2 dx dy
    f, radial = M.nps_radial(rois, 0.6)
    # polar integral up to Nyquist covers the disc inscribed in the spectrum square: pi/4 of the variance for white noise
    inside = f <= 0.5 / 0.6
    assert np.sum((radial * 2 * np.pi * f * (f[1] - f[0]))[inside]) == pytest.approx(np.pi / 4 * variance, rel=0.1)
    assert radial[1:6].mean() == pytest.approx(variance * 0.36, rel=0.1)


def test_nps_shows_correlated_noise():
    from scipy.ndimage import gaussian_filter

    white = RNG.normal(0, 1, (64, 32, 32))
    smoothed = gaussian_filter(white, (0, 1.5, 1.5), mode="wrap")
    _, white_nps = M.nps_radial(white, 1.0)
    _, smooth_nps = M.nps_radial(smoothed, 1.0)
    assert smooth_nps[1] > 5 * smooth_nps[-3] and white_nps[1] < 2 * white_nps[-3]


def test_mtf_from_edge_gaussian_blur():
    sigma, px = 0.8, 0.25
    x = (np.arange(128) - 63.5) * px
    f, mtf = M.mtf_from_edge(0.5 * (1 + erf(x / (sigma * np.sqrt(2)))), px)
    keep = f < 0.35
    assert mtf[0] == 1
    assert np.abs(mtf[keep] - np.exp(-2 * np.pi ** 2 * sigma ** 2 * f[keep] ** 2)).max() < 0.02


def test_mtf_from_disc_gaussian_blur():
    from scipy.ndimage import gaussian_filter

    px, sigma_mm = 0.5, 1.0
    yy, xx = np.indices((160, 160))
    disc = 100.0 * (np.hypot(yy - 79.3, xx - 80.2) < 40)  # 20 mm radius
    f, mtf = M.mtf_from_disc(gaussian_filter(disc, sigma_mm / px), px, half_width_mm=6)
    keep = (f > 0) & (f < 0.3)
    assert np.abs(mtf[keep] - np.exp(-2 * np.pi ** 2 * sigma_mm ** 2 * f[keep] ** 2)).max() < 0.05
    f2, mtf2 = M.mtf_from_disc(gaussian_filter(disc, 2 * sigma_mm / px), px, half_width_mm=6)
    assert np.interp(0.15, f2, mtf2) < np.interp(0.15, f, mtf) - 0.1  # more blur, lower MTF


@pytest.mark.parametrize("noise", [0, 0.02])
@pytest.mark.parametrize("fwhm", [0.6, 1.2, 2.0])
def test_mtf_from_disc_is_unbiased(fwhm, noise):
    """Sharp and wide blurs at 0.5 mm pixels, up to the Nyquist frequency, without and with noise."""
    px, sigma = 0.5, fwhm / 2.3548
    yy, xx = (np.indices((128, 128)) - 63.5) * px
    disc = 0.5 * (1 - erf((np.hypot(yy - 0.1, xx + 0.13) - 20) / (sigma * np.sqrt(2))))
    f, mtf = M.mtf_from_disc(disc + noise * np.random.default_rng(0).normal(size=disc.shape), px)
    error = (mtf - np.exp(-2 * (np.pi * sigma * f) ** 2))[f <= 1]
    assert np.sqrt(np.mean(error ** 2)) < 0.015


@pytest.mark.parametrize("radius", [5, 9, 12])
def test_mtf_from_disc_smaller_than_the_profile(radius):
    """The default profile reaches 8 pixels inwards: past the centre there is nothing, and near it some bins are empty."""
    sigma = 2 / 2.3548
    yy, xx = np.indices((96, 96)) - 47.5
    disc = 0.5 * (1 - erf((np.hypot(yy, xx) - radius) / (sigma * np.sqrt(2))))
    f, mtf = M.mtf_from_disc(disc, 1.0)
    assert np.abs(mtf - np.exp(-2 * (np.pi * sigma * f) ** 2))[f <= 0.4].max() < 0.06


def legacy_reference(definition, pred, gt, percentile=None):
    """The original lines, copied. Each call states file:line in the legacy tree (../legacy)."""
    if definition == "ncc1701":  # NCC1701/Engineering/utilities.py:68 calc_metircs
        return sk_ssim(gt, pred, data_range=1)
    if definition == "ncc1701-median":  # NCC1701/Engineering/utilities.py:53-64 getSSIM (data_range=1 default)
        return float(np.median([sk_ssim(gt[i, j], pred[i, j], data_range=1)
                                for i in range(gt.shape[0]) for j in range(gt.shape[1])]))
    if definition == "pdunet":  # pd-unet-mri/utilities/save_recons.py:71, multichannel=True is channel_axis=-1 since skimage 0.19
        return sk_ssim(gt, pred, data_range=pred.max() - pred.min(), channel_axis=-1)
    if definition == "conebeam":  # pd-unet-conebeam/utils.py:22-28
        return sk_ssim(np.clip(pred / percentile, 0, 1), np.clip(gt / percentile, 0, 1), gaussian_weights=True,
                       channel_axis=0, data_range=1.0)
    if definition == "superres":  # superres/training/Evaluation.py:130
        return sk_ssim(gt, pred, data_range=gt.max() - gt.min())


@pytest.mark.parametrize("definition", list(M.LEGACY_SSIM))
def test_ssim_legacy_equals_original_formula(definition):
    shape = (2, 2, 20, 20) if definition == "ncc1701-median" else (12, 20, 20)
    gt = 3 * smooth(shape)
    pred = gt + 0.3 * RNG.standard_normal(shape)
    kwargs = {"percentile": 2.5} if definition == "conebeam" else {}
    got = M.ssim_legacy(definition, pred, gt, **kwargs)
    assert got == pytest.approx(legacy_reference(definition, pred, gt, **kwargs), abs=1e-12)
    if definition != "ncc1701-median":  # not an alias of the fixed definition
        assert abs(got - M.ssim(pred, gt, np.ptp(gt), "3d")) > 1e-4


def test_ssim_legacy_unknown():
    with pytest.raises(ValueError, match="unknown definition"):
        M.ssim_legacy("nope", np.zeros((8, 8)), np.zeros((8, 8)))


def test_complex_l1_and_rmse_losses():
    a = torch.tensor([1 + 2j, 3 - 1j])
    b = torch.tensor([0 + 0j, 3 + 1j])
    assert build_loss("complex-l1")(a, b).item() == pytest.approx((1 + 0) / 2 + (2 + 2) / 2)
    assert build_loss("rmse")(torch.ones(4), torch.zeros(4)).item() == pytest.approx(1)
    assert build_loss("rmse")(torch.tensor([3.0, 4.0]), torch.zeros(2)).item() == pytest.approx(12.5 ** 0.5)
    loss = build_loss("magnitude-phase")
    z = torch.exp(1j * torch.rand(10)) * 2
    assert loss(z, z).item() == pytest.approx(0, abs=1e-6)
    assert loss(z * torch.exp(torch.tensor(0.3j)), z).item() == pytest.approx(0.3, abs=1e-5)


def test_restoration_loss():
    x = torch.tensor(smooth((1, 1, 176, 176)), dtype=torch.float32)
    noisy = x + 0.1 * torch.randn_like(x)
    loss = build_loss({"type": "restoration", "alpha": 0.5, "data_range": 1.0})
    assert loss(x, x).item() == pytest.approx(0, abs=1e-5)
    both, ms_only, l1_only = (build_loss({"type": "restoration", "alpha": a})(noisy, x).item() for a in (0.5, 1.0, 0.0))
    assert both == pytest.approx(0.5 * ms_only + 0.5 * l1_only, rel=1e-5) and ms_only > 0
    assert l1_only == pytest.approx((noisy - x).abs().mean().item(), rel=0.1)  # gaussian-weighted mean of |d| ~ its mean
    assert build_loss({"type": "restoration", "alpha": 0.0})(x + 0.2, x).item() == pytest.approx(0.2, abs=1e-5)
