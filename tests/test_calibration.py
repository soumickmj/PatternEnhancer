import numpy as np
import pytest
import torch

from patternenhancer.Engineering.datasets.io import Volume
from patternenhancer.Engineering.datasets.phantom import Phantom
from patternenhancer.Engineering.metrics import nps_radial
from patternenhancer.Engineering.physics import build_physics, calibration
from patternenhancer.Engineering.simulate import Simulator

SPACING = (0.4, 0.3, 0.3)


def rng(seed=0):
    return torch.Generator().manual_seed(seed)


def test_noise_has_the_sigma_and_spectrum_asked_for():
    y = torch.full((1, 1, 200, 64, 64), 40.0)
    noise = calibration.ct_image_noise(y, None, rng(), 25.0, pixel_mm=0.5, nps={"peak": 0.3})[0, 0] - 40
    assert float(noise.std()) == pytest.approx(25, rel=0.02)
    f, nps = nps_radial(noise.numpy(), 0.5)
    assert f[nps.argmax()] == pytest.approx(0.3, abs=0.07)
    # HU^2 mm^2: the integral over the plane is the variance, so the scale is right too
    shape = f * np.exp(-0.5 * (f / 0.3) ** 2)
    inside = (f > 0.1) & (f < 0.8)
    ratio = nps[inside] / shape[inside]
    assert ratio.std() / ratio.mean() < 0.06
    between = np.corrcoef(noise[:-1].ravel(), noise[1:].ravel())[0, 1]
    assert abs(between) < 0.01
    measured = calibration.measure_noise(noise.numpy(), 0.5)
    again = calibration.ct_image_noise(y, None, rng(1), **measured)[0, 0] - 40
    assert nps_radial(again.numpy(), 0.5)[1][3:40] == pytest.approx(nps[3:40], rel=0.15)


def test_noise_is_reproducible_and_refuses_fourier_data():
    y = torch.zeros(1, 1, 4, 16, 16)
    noisy = [calibration.ct_image_noise(y, None, rng(s), 10.0, nps={"peak": 0.2}) for s in (3, 3, 4)]
    assert torch.equal(noisy[0], noisy[1]) and not torch.equal(noisy[0], noisy[2])
    with pytest.raises(ValueError, match="Fourier"):
        calibration.ct_image_noise(y + 0j, None, rng(), 10.0)
    with pytest.raises(ValueError, match="peak"):
        calibration.ct_image_noise(y, None, rng(), 10.0, nps={"corner": 1})


def simulated_pair(shift=0.0, noise=(6.0, 20.0), profile="trapezoid"):
    """Truth seen through an operator on a grid twice as fine as the one the calibration uses."""
    truth = Phantom((48, 48, 52), length=1, n_ellipses=30, window=(-1000, 800))[0]["x"][None]
    physics = build_physics({"type": "sr-ct", "img_size": (48, 48, 52), "spacing": SPACING, "slice_fwhm": 2.4,
                             "slice_increment": 1.6, "slice_profile": profile, "blur": {"fwhm": 0.9}})
    truth[..., 16:, 14:34, 16:36] = 50.0  # water for the noise
    y = Simulator(physics, fine=2).measure(truth)
    high = calibration.ct_image_noise(truth, None, rng(1), noise[0])
    low = calibration.ct_image_noise(y, None, rng(2), noise[1], 0.3, {"peak": 0.6})
    affine = np.array([[0, -0.3, 0, 5], [-0.3, 0, 0, 7], [0, 0, 0.4, -30], [0, 0, 0, 1.0]])
    low_affine = physics.lr_affine(affine)
    low_affine[2, 3] += shift
    return Volume(high[0, 0], affine, SPACING), Volume(low[0, 0], low_affine, (1.6, 0.3, 0.3))


def test_pair_gives_back_the_parameters():
    high, low = simulated_pair()
    block, report = calibration.calibrate_pair(high, low, noise_roi=((6, 11), (18, 30), (20, 32)))
    physics = block["physics"]
    assert physics["slice_profile"] == "trapezoid" and not report["at_bound"]
    assert physics["slice_fwhm"] == pytest.approx(2.4, rel=0.05)
    assert physics["blur"]["fwhm"] == pytest.approx(0.9, rel=0.07)
    assert physics["slice_increment"] == pytest.approx(1.6) and physics["factor"] == pytest.approx([1, 1])
    assert block["noise"]["sigma"] == pytest.approx(20, rel=0.12)
    # the block is what a recipe takes
    built = Simulator({**physics, "img_size": (16, 16, 16)}, fine=1)
    assert built.physics.lr_size == (4, 16, 16)
    assert calibration.ct_image_noise(torch.zeros(1, 1, 4, 16, 16), None, rng(), **{k: v for k, v in block["noise"].items()
                                                                               if k != "type"}).std() > 10


def test_pair_must_be_aligned():
    high, low = simulated_pair(shift=0.8)  # two voxels off: the fit must not hide it
    moved = calibration.calibrate_pair(high, low, profiles=["trapezoid"])[1]["rms_hu"]["trapezoid"]
    high, low = simulated_pair()
    right = calibration.calibrate_pair(high, low, profiles=["trapezoid"])[1]["rms_hu"]["trapezoid"]
    assert moved > 1.5 * right
    low.affine = low.affine @ np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    with pytest.raises(ValueError, match="parallel"):
        calibration.calibrate_pair(high, low)


def test_phantom_measurements():
    n, pixel, fwhm = 161, 0.3, 1.2
    fine = 4
    grid = (np.arange(n * fine) - (n * fine - 1) / 2) * pixel / fine
    disc = torch.from_numpy((np.hypot(*np.meshgrid(grid, grid)) < 12.3) * 1000.0)
    image = torch.nn.functional.avg_pool2d(disc[None, None], fine)
    blurred = build_physics({"type": "sr-ct", "img_size": (n, n), "spacing": pixel, "blur": {"fwhm": fwhm}}).A(image)
    low, high = (calibration.fwhm_from_disc(i[0, 0].numpy(), pixel) for i in (blurred, image))
    assert np.sqrt(low**2 - high**2) == pytest.approx(fwhm, rel=0.05)

    z = np.arange(-10, 10, 0.5) + 0.13
    assert calibration.slice_width(80 + 500 * np.exp(-4 * np.log(2) * (z / 2.4) ** 2), 0.5) == pytest.approx(2.4, rel=0.02)
    with pytest.raises(ValueError, match="half"):
        calibration.slice_width(np.arange(10.0), 0.5)
