import math

import numpy as np
import pytest
import scipy.ndimage
import torch

from patternenhancer.Engineering.physics.base import build_physics
from patternenhancer.Engineering.physics.fft import fftc, sinc_resize
from patternenhancer.Engineering.simulate import Simulator

CT3 = {"type": "sr-ct", "img_size": (12, 16, 18), "spacing": (0.4, 0.3, 0.3)}
THICK = {"slice_fwhm": 2.0, "slice_increment": 1.0, "slice_profile": "trapezoid", "blur": {"fwhm": 0.7}, "factor": 2}
CONFIGS = {
    "kspace2d": {"type": "sr-kspace", "img_size": (16, 18), "factor": 2},
    "kspace-odd": {"type": "sr-kspace", "img_size": (15, 18), "lr_size": (6, 7)},
    "kspace3d": {"type": "sr-kspace", "img_size": (8, 12, 10), "factor": (2, 1.5, 1)},
    "kspace-zeropad": {"type": "sr-kspace", "img_size": (16, 18), "fraction": 0.25, "zeropad": True},
    "kspace-dynamic": {"type": "sr-kspace", "img_size": (7, 16, 18), "fraction": 0.0625, "axes": (-2, -1), "slice_step": 2},
    "image2d": {"type": "sr-image", "img_size": (16, 18), "factor": 2.5},
    "image3d": {"type": "sr-image", "img_size": (12, 14, 16), "factor": (3.5, 1, 3)},
    "ct2d": {"type": "sr-ct", "img_size": (16, 18), "spacing": 0.3, "blur": {"mtf10": 0.8}, "factor": 2},
    "ct-coronal": {"type": "sr-ct", "img_size": (16, 18), "spacing": (0.4, 0.3), "slice_axis": -2, "slice_fwhm": 1.2},
    "ct3d": {**CT3, **THICK},
    "ct3d-gaps": {**CT3, "slice_fwhm": 0.4, "slice_increment": 1.6, "mode": "cubic"},
    "ct3d-measured": {**CT3, "slice_profile": [[-1, 0, 0.5], [0, 1, 0]], "slice_increment": 0.8,
                      "blur": {"curve": [[0, 0.5, 1.5], [1, 0.6, 0]]}, "factor": (1.5, 2)},
    "fourier2d": {"type": "sr-ct-fourier", "img_size": (16, 18), "spacing": 0.3, "blur": {"mtf50": 0.5}, "factor": 2},
    "fourier3d": {**CT3, **THICK, "type": "sr-ct-fourier", "pad": 3},
    "identity": {"type": "identity"},
}


def size(name):
    return CONFIGS[name].get("img_size", (6, 8))


@pytest.mark.parametrize("fine", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("name", CONFIGS)
def test_adjoint(name, dtype, fine):
    if name == "identity" and fine == 2:
        pytest.skip("no finer grid")
    physics = build_physics(CONFIGS[name])
    physics = physics.refine(fine) if fine > 1 else physics
    assert physics.relative_adjoint_error(torch.zeros(1, 1, *(n * fine for n in size(name)), dtype=dtype)) < 1e-5


@pytest.mark.parametrize("name", CONFIGS)
def test_constants_are_preserved(name):
    physics = build_physics(CONFIGS[name])
    x = torch.full((2, 1, *size(name)), -1000.0)
    y = physics.A(x)
    if name.startswith("fourier"):
        assert y.is_complex()
    else:
        assert not y.is_complex() and torch.allclose(y, torch.tensor(-1000.0), atol=2e-3)
    for back in (physics.init, physics.backproject):
        assert back(y).shape == x.shape and not back(y).is_complex()
        assert torch.allclose(back(y), x, atol=5e-3)
    if name != "identity":
        fine = physics.refine(2).A(torch.full((2, 1, *(2 * n for n in size(name))), -1000.0))
        assert fine.shape == y.shape and torch.allclose(fine, y, atol=0.02)


@pytest.mark.parametrize("config", [
    {"type": "sr-kspace", "factor": 1}, {"type": "sr-image", "factor": 1}, {"type": "sr-ct", "spacing": 0.5},
    {"type": "sr-ct", "spacing": 0.5, "slice_fwhm": 0.5, "slice_increment": 0.5, "factor": 1}])
def test_factor_one_is_the_identity(config):
    physics = build_physics({**config, "img_size": (5, 8, 9)})
    x = torch.randn(1, 1, 5, 8, 9)
    for f in (physics.A, physics.A_adjoint, physics.init, physics.backproject):
        assert torch.equal(f(x), x)


def test_fourier_without_degradation_is_the_fft():
    x = torch.randn(1, 1, 6, 8, 9)
    physics = build_physics({"type": "sr-ct-fourier", "img_size": (6, 8, 9), "spacing": 1.0, "pad": 0})
    assert torch.allclose(physics.A(x), fftc(x, (-3, -2, -1)), atol=1e-5)


# --- sr-kspace

@pytest.mark.parametrize("shape,fraction", [((16, 18, 6), 0.25), ((15, 22, 5), 0.0625), ((20, 13, 4), 0.1)])
def test_legacy_scale_equals_original(legacy, shape, fraction):
    legacy("FTSuperResDynMRI")
    from utils.customutils import createCenterRatioMask, performUndersampling

    volume = np.random.default_rng(0).random(shape)  # (H, W, slices)
    mask = createCenterRatioMask(volume[..., 0], fraction)
    want = abs(performUndersampling(volume, mask=mask, zeropad=False))[..., ::2]
    x = torch.from_numpy(volume).movedim(-1, 0)[None, None]
    config = {"type": "sr-kspace", "img_size": x.shape[2:], "fraction": fraction, "axes": (-2, -1), "slice_step": 2}
    physics = build_physics({**config, "legacy_scale": True})
    y = physics.A(x)
    assert torch.allclose(y[0, 0].movedim(0, -1), torch.from_numpy(want), atol=1e-10)
    assert torch.allclose(physics.backproject(physics.A(torch.ones_like(x))), torch.ones_like(x))
    # the corrected operator: the same complex image at the right brightness
    good = build_physics(config).A(x + 0j).abs() * (shape[0] * shape[1] / mask.sum())
    assert torch.allclose(good, y, atol=1e-10)

    zero = build_physics({**config, "slice_step": 1, "zeropad": True}).A(x)
    want = performUndersampling(volume, mask=mask, zeropad=True).real
    assert torch.allclose(zero[0, 0].movedim(0, -1), torch.from_numpy(want), atol=1e-10)


def test_kspace_pseudo_inverse_is_consistent():
    physics = build_physics(CONFIGS["kspace-odd"])
    y = physics.A(torch.randn(1, 1, 15, 18, dtype=torch.cdouble))
    assert torch.allclose(physics.A(physics.A_dagger(y)), y, atol=1e-3)


# --- sr-image

@pytest.mark.parametrize("factor", [2, 2.5, 3, 3.5, 4, (1, 3.3, 1.05)])
def test_image_resampling_equals_scipy(factor):
    """The calls that fslpy's resample makes, as far as we know."""
    shape = (33, 30, 41)
    x = np.random.default_rng(0).random(shape)
    new = [round(n / f) for n, f in zip(shape, np.broadcast_to(factor, 3))]
    ratio = np.array(shape) / new
    smooth = scipy.ndimage.gaussian_filter(x, np.where(ratio >= 1.1, 0.425 * ratio, 0))
    want = scipy.ndimage.affine_transform(smooth, np.diag(ratio), output_shape=new, order=1, mode="nearest")
    physics = build_physics({"type": "sr-image", "img_size": shape, "factor": factor})
    y = physics.A(torch.from_numpy(x)[None, None])
    assert torch.allclose(y[0, 0], torch.from_numpy(want), atol=1e-10)
    assert torch.allclose(physics.init(y), sinc_resize(y, shape), atol=1e-10)


# --- sr-ct

@pytest.mark.parametrize("width,offset,want", [
    (3, 0, [0, 1 / 3, 1 / 3, 1 / 3, 0]), (2.5, 0, [0, 0.3, 0.4, 0.3, 0]), (5, 0, [0.2] * 5), (1, 0, [0, 0, 1, 0, 0])])
def test_box_profile_on_an_impulse(width, offset, want):
    """Spacing 0.5 mm, one slice per voxel: the response to an impulse is the profile."""
    physics = build_physics({"type": "sr-ct", "img_size": (11, 4, 4), "spacing": 0.5, "slice_fwhm": width * 0.5,
                             "slice_increment": 0.5})
    x = torch.zeros(1, 1, 11, 4, 4, dtype=torch.double)
    x[:, :, 5] = 1
    y = physics.A(x)[0, 0, :, 0, 0]
    assert torch.allclose(y[3:8], torch.tensor(want, dtype=torch.double)) and abs(y.sum() - 1) < 1e-12


def test_contiguous_thick_slices_are_block_means():
    x = torch.randn(1, 1, 12, 4, 4, dtype=torch.double)
    y = build_physics({"type": "sr-ct", "img_size": (12, 4, 4), "spacing": (0.2, 1, 1), "slice_fwhm": 0.6}).A(x)
    assert torch.allclose(y, x.unflatten(2, (4, 3)).mean(3))


@pytest.mark.parametrize("shape", ["gaussian", "trapezoid", "box"])
def test_profile_width_is_the_fwhm(shape):
    physics = build_physics({"type": "sr-ct", "img_size": (201, 1, 1), "spacing": (0.1, 1, 1), "slice_fwhm": 4.0,
                             "slice_increment": 0.1, "slice_profile": shape})
    x = torch.zeros(1, 1, 201, 1, 1, dtype=torch.double)
    x[:, :, 100] = 1
    y = physics.A(x).flatten()
    assert abs(int((y > y.max() / 2 * (1 + 1e-9)).sum()) * 0.1 - 4.0) <= 0.1001


@pytest.mark.parametrize("blur,f,mtf", [
    ({"mtf50": 0.5}, 0.5, 0.5), ({"mtf10": 0.5}, 0.5, 0.1), ({"mtf10": 1.25}, 1.25, 0.1),
    ({"fwhm": 1.0}, 0.5, math.exp(-(math.pi * 0.5) ** 2 / (4 * math.log(2)))),
    ({"curve": [[0, 0.5, 1.0], [1, 0.7, 0]]}, 0.25, 0.85)])
@pytest.mark.parametrize("factor", [1, 2])
def test_sinusoid_is_attenuated_by_the_mtf(blur, f, mtf, factor):
    """Frequencies in cycles/mm on a 0.25 mm grid; with factor 2 the samples lie between voxels."""
    n, mm = 256, 0.25
    physics = build_physics({"type": "sr-ct", "img_size": (4, n), "spacing": mm, "blur": blur, "factor": factor})
    position = torch.arange(n, dtype=torch.double) * mm
    samples = position.unfold(0, factor, factor).mean(1)
    y = physics.A(torch.sin(2 * math.pi * f * position + 0.3).expand(1, 1, 4, n))[0, 0, 0]
    want = mtf * torch.sin(2 * math.pi * f * samples + 0.3)
    middle = slice(len(y) // 4, -len(y) // 4)
    assert torch.allclose(y[middle], want[middle], atol=2e-3)


def test_encoding_the_lr_image_gives_the_fourier_measurement():
    physics, image = build_physics(CONFIGS["fourier3d"]), build_physics(CONFIGS["ct3d"])
    x = torch.randn(1, 1, *size("ct3d"))
    assert torch.allclose(physics.encode(image.A(x)), physics.A(x), atol=1e-5)
    assert torch.allclose(physics.init(physics.A(x)), image.init(image.A(x)), atol=1e-5)


def test_fourier_transform_is_a_diagonal_low_pass():
    """Without decimation and away from the borders, y_F = MTF * F x."""
    n, mm = 64, 0.5
    physics = build_physics({"type": "sr-ct-fourier", "img_size": (n, n), "spacing": mm, "blur": {"fwhm": 1.5}})
    r = (torch.arange(n, dtype=torch.double) - n // 2) / 5
    x = torch.exp(-r[:, None] ** 2 - r**2)[None, None]
    f = torch.fft.fftshift(torch.fft.fftfreq(n, mm, dtype=torch.double))
    sigma = 1.5 / math.sqrt(8 * math.log(2))
    mtf = torch.exp(-2 * (math.pi * sigma) ** 2 * (f[:, None] ** 2 + f**2))
    assert torch.allclose(physics.A(x), mtf * fftc(x), atol=1e-6)


# --- geometry

def ramps(shape):
    """One linear function of position per axis, plus their affine."""
    return torch.stack(torch.meshgrid(*(torch.arange(n, dtype=torch.double) for n in shape), indexing="ij"))[:, None]


GEOMETRY = {k: {**CONFIGS[k], "img_size": s} for k, s in [
    ("image3d", (56, 60, 63)), ("ct3d", (48, 50, 52)), ("ct3d-gaps", (50, 48, 52)), ("ct2d", (51, 48))]}


@pytest.mark.parametrize("name", GEOMETRY)
def test_affine_and_interpolation_are_voxel_centre_correct(name):
    config = {**GEOMETRY[name], "mode": "linear"}
    physics, shape = build_physics(config), config["img_size"]
    x = ramps(shape)
    y = physics.A(x)
    inside = (..., *(slice(m // 3, -(m // 3)) for m in y.shape[2:]))
    # the value of ramp a in LR voxel j is the HR index of its centre; the affine must say the same
    affine = np.array([[0, 0.3, 0, 5], [-0.4, 0, 0, 6], [0, 0, 0.7, 7], [0, 0, 0, 1]])
    low = physics.lr_affine(affine)
    order = [-2, -1, -3][:len(shape)]  # file order (H, W, D)

    def world(matrix, coordinates):
        return torch.einsum("ij,j...->i...", torch.from_numpy(matrix[:3, :len(shape)]), coordinates[order])

    assert torch.allclose(world(low, ramps(y.shape[2:])[:, 0])[inside]
                          + torch.from_numpy(low[:3, 3] - affine[:3, 3]).view(-1, *[1] * len(shape)),
                          world(affine, y[:, 0])[inside], atol=1e-6)
    inside = (..., *(slice(n // 3, -(n // 3)) for n in shape))
    assert torch.allclose(physics.init(y)[inside], x[inside], atol=1e-6)


def test_the_lr_affine_does_not_depend_on_the_hr_grid():
    physics = build_physics(CONFIGS["ct3d"])
    fine = np.diag([0.15, 0.15, 0.2, 1.0])  # (H, W, D)
    fine[:3, 3] = [-0.075, -0.075, -0.1]  # the corners of both grids coincide
    assert np.allclose(physics.refine(2).lr_affine(fine), physics.lr_affine(np.diag([0.3, 0.3, 0.4, 1.0])))


@pytest.mark.parametrize("name", ["kspace2d", "kspace-odd", "kspace-dynamic", "image2d", "image3d", "ct2d", "ct3d", "ct3d-gaps"])
def test_fine_grid_is_registered(name):
    """A smooth blob simulated from a finer grid lands on the same LR samples, with no sub-voxel shift."""
    physics = build_physics(CONFIGS[name])

    def blob(f):
        axes = [((torch.arange(n * f, dtype=torch.double) + 0.5) / f - 0.5 - n / 2 + 0.7) / (n / 3.5) for n in size(name)]
        return torch.exp(-sum(a**2 for a in torch.meshgrid(*axes, indexing="ij")))[None, None]

    y, fine = physics.A(blob(1)), physics.refine(2).A(blob(2))
    assert (fine - y).abs().max() < 0.015


@pytest.mark.parametrize("name", ["kspace-odd", "kspace2d"])
def test_sinc_init_returns_to_the_hr_positions(name):
    x = torch.ones(1, 1, *size(name), dtype=torch.double)
    for d, n in enumerate(size(name), start=2):
        wave = 1 + torch.cos(2 * math.pi * (torch.arange(n, dtype=torch.double) - 2.3) / n)
        x = x * wave.view([-1 if i == d else 1 for i in range(4)])
    physics = build_physics(CONFIGS[name])
    assert torch.allclose(physics.init(physics.A(x)), x, atol=1e-10)
    assert torch.allclose(physics.backproject(physics.A(x)), x, atol=1e-10)


def test_trilinear_init_is_torch_interpolate():
    physics = build_physics({**CONFIGS["kspace-dynamic"], "mode": "trilinear"})
    y = physics.A(torch.rand(1, 1, *size("kspace-dynamic")))
    want = torch.nn.functional.interpolate(y, size=size("kspace-dynamic"), mode="trilinear", align_corners=False)
    assert torch.equal(physics.init(y), want)


def test_uncovered_slices_are_interpolated():
    physics = build_physics(CONFIGS["ct3d-gaps"])
    back = physics.backproject(physics.A(ramps(size("ct3d-gaps")).float()))
    z = back[0, 0, :, 0, 0]
    assert ((z[1:] - z[:-1]) > -1e-3).all() and z[-1] - z[0] > 6  # no empty slices between the samples


def test_simulator_and_half_precision():
    for name in ("kspace2d", "image2d", "ct3d", "fourier3d"):
        out = Simulator(CONFIGS[name], noise=None)(torch.rand(1, 1, *size(name)), [0])
        assert out["x0"].shape == out["x"].shape
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = build_physics(CONFIGS["ct3d"]).A(torch.full((1, 1, *size("ct3d")), 1001.0))
    assert y.dtype == torch.float32 and torch.allclose(y, torch.tensor(1001.0), atol=1e-2)


@pytest.mark.parametrize("config", [
    {"type": "sr-kspace", "img_size": (8, 8)}, {"type": "sr-kspace", "img_size": (8, 8), "lr_size": (9, 4)},
    {"type": "sr-kspace", "img_size": (8, 8), "fraction": 0}, {"type": "sr-kspace", "img_size": (8, 8, 8), "fraction": 0.2},
    {"type": "sr-kspace", "img_size": (8, 8, 8), "factor": 2, "slice_step": 2},
    {"type": "sr-image", "img_size": (8, 8), "factor": 0.5}, {"type": "sr-image", "img_size": (8, 8), "factor": (2, 2, 2)},
    {"type": "sr-ct", "img_size": (8, 8), "spacing": 1, "slice_fwhm": 2}, {**CT3, "slice_profile": "triangle"},
    {**CT3, "slice_profile": [[0, 1], [1, 1]]}, {**CT3, "blur": {"fwhm": -1}}, {**CT3, "blur": {"sigma": 1}},
    {**CT3, "mode": "lanczos"}])
def test_wrong_arguments_are_refused(config):
    with pytest.raises(ValueError):
        build_physics(config)


def test_wrong_image_size_is_refused():
    with pytest.raises(ValueError, match="built for"):
        build_physics({"type": "sr-image", "img_size": (8, 8), "factor": 1}).A(torch.zeros(1, 1, 9, 8))
