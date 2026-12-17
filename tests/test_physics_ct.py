import importlib
import math
import sys
import types

import pytest
import torch

from patternenhancer.Engineering.physics import build_physics, ct
from patternenhancer.Engineering.physics.ct import ct_noise, hu2mu, mu2hu, select_views
from patternenhancer.Engineering.simulate import Simulator

MU = 0.02
no_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
PARALLEL = {"type": "ct-parallel", "img_size": (64, 64), "n_angles": 90, "n_detectors": 95}
FAN = {"type": "ct-fan", "img_size": (64, 64), "n_angles": 180, "n_detectors": 189, "source_distance": 60.0,
       "detector_distance": 22.5}  # a wide fan, so that forgotten weights show
# other spacings: a scale fitted to unit spacing would fail
SPACED = {"pixel_spacing": 0.7, "detector_spacing": 0.6}
CASES = [PARALLEL, {**PARALLEL, **SPACED, "n_detectors": 121}, FAN, {**FAN, **SPACED}]
CONE = {"type": "ct-cone", "img_size": (48, 48, 48), "n_angles": 120, "n_detectors": (90, 150), "detector_spacing": (1.4, 1.3),
        "source_distance": 60.0, "detector_distance": 40.0}  # wide as well


def ball(size, spacing, centre, radius):
    """Attenuation MU inside `radius`, partial pixels from sub-samples, and the distance to the centre. In mm."""
    over = 8 if len(size) == 2 else 3
    axes = [((torch.arange(n * over) + 0.5) / over - n / 2) * spacing - c for n, c in zip(size, centre)]
    distance = sum(a.view(-1, *[1] * i) ** 2 for a, i in zip(axes, reversed(range(len(size))))).sqrt()
    pool = torch.nn.functional.avg_pool2d if len(size) == 2 else torch.nn.functional.avg_pool3d
    return pool(MU * (distance < radius).float()[None, None], over), pool(distance[None, None], over)[0, 0]


def test_hu():
    hu = torch.tensor([-1000.0, 0.0, 1000.0])
    assert torch.allclose(hu2mu(hu), torch.tensor([0.0, 0.02, 0.04]))
    assert torch.allclose(mu2hu(hu2mu(hu)), hu, atol=1e-3)


@pytest.mark.parametrize("config", CASES)
def test_line_integrals_in_mm(config):
    """Chords of an off-centre disc, for every ray: covers scale, ray obliquity, angle sign and detector direction."""
    physics = build_physics(config)
    p = physics.pixel_spacing
    x0, y0, r = 9 * p, -5 * p, 16 * p
    y = physics.A(ball((64, 64), p, (y0, x0), r)[0])[0, 0]
    a = torch.deg2rad(physics.angles[0])
    s = (torch.arange(physics.n_detectors) - (physics.n_detectors - 1) / 2)[:, None] * config.get("detector_spacing", 1)
    if config["type"] == "ct-parallel":
        offset = s - (x0 * a.cos() - y0 * a.sin())
    else:  # from the source at the rotated (0, -60) to the detector pixel at (s, 22.5)
        across, along = x0 * a.cos() - y0 * a.sin(), x0 * a.sin() + y0 * a.cos() + 60.0
        offset = (s * along - 82.5 * across) / torch.hypot(s, torch.tensor(82.5))
    want = 2 * MU * (r ** 2 - offset ** 2).clamp(min=0).sqrt()
    inner = offset.abs() < 0.9 * r  # the chord is steep at the rim
    assert y.shape == want.shape
    assert (y - want).abs()[inner].max() < 0.02 * 2 * MU * r
    assert abs(float(y[inner].sum() / want[inner].sum()) - 1) < 3e-3


def test_parallel_equals_deepinv():
    from deepinv.physics import Tomography

    x = ball((48, 48), 1, (4, -9), 10)[0] + ball((48, 48), 1, (-8, 3), 6)[0]
    angles = torch.arange(0, 180, 7.0)
    theirs = Tomography(angles=angles, img_width=48, normalize=False).A(x)
    ours = build_physics({"type": "ct-parallel", "img_size": (48, 48), "n_detectors": 68, "angles": angles}).A(x)
    assert (ours - theirs).norm() / theirs.norm() < 0.01


@pytest.mark.parametrize("config", CASES)
@pytest.mark.parametrize("name", ["hann", "ramp"])
def test_fbp_returns_mu_in_place(config, name):
    physics = build_physics({**config, "filter": name})
    p = physics.pixel_spacing
    x, distance = ball((64, 64), p, (-5 * p, 9 * p), 16 * p)
    reco = physics.init(physics.A(x))[0, 0]
    inside = reco[distance < 13 * p]
    assert abs(float(inside.mean()) / MU - 1) < 0.01
    assert (inside / MU - 1).abs().max() < 0.06
    assert reco[(distance > 20 * p) & (distance < 24 * p)].abs().mean() < 0.02 * MU


@pytest.mark.parametrize("config", [PARALLEL, FAN])
@pytest.mark.parametrize("size", [(64, 64), (40, 57)])
def test_adjoint(config, size):
    physics = build_physics({**config, "img_size": size})
    assert physics.relative_adjoint_error(torch.zeros(1, 2, *size)) < 1e-4


@pytest.mark.parametrize("config", [PARALLEL, FAN])
def test_gradients(config):
    """Numerical against analytic, first and second order, through all three maps."""
    physics = build_physics({**config, "img_size": (5, 6), "n_angles": 3, "n_detectors": 7})
    x = torch.randn(2, 1, 5, 6, dtype=torch.float64, requires_grad=True)
    y = torch.randn(2, 1, 7, 3, dtype=torch.float64, requires_grad=True)
    for function, argument in ((physics.A, x), (physics.A_adjoint, y), (physics.backproject, y)):
        assert torch.autograd.gradcheck(function, argument)
        assert torch.autograd.gradgradcheck(lambda z, f=function: f(z) ** 2, argument)


@pytest.mark.parametrize("config", [PARALLEL, FAN])
def test_chunking_changes_nothing(config, monkeypatch):
    physics = build_physics({**config, "n_angles": 20})
    x, y = torch.rand(2, 1, 64, 64), torch.rand(2, 1, physics.n_detectors, physics.angles.shape[1])
    whole = physics.A(x), physics.A_adjoint(y), physics.backproject(y)
    monkeypatch.setattr(ct, "SAMPLES", 7 * 2 * physics.n_detectors * 64)
    for a, b in zip(whole, (physics.A(x), physics.A_adjoint(y), physics.backproject(y))):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-5)


def check_angles_per_sample(config, x, device="cpu"):
    physics = build_physics(config, device)
    angles = torch.stack([physics.angles[0, :6], physics.angles[0, 10:16]])
    singles = [build_physics({**config, "angles": a}, device) for a in angles]
    physics.update(angles=angles)
    y = physics.A(x)
    assert torch.allclose(y, torch.cat([p.A(x[i:i + 1]) for i, p in enumerate(singles)]), atol=1e-5)
    for f in ("A_adjoint", "backproject"):
        want = torch.cat([getattr(p, f)(y[i:i + 1]) for i, p in enumerate(singles)])
        assert torch.allclose(getattr(physics, f)(y), want, rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError, match="update"):
        physics.A(x[:1])
    assert torch.equal(physics.refine(2).angles, physics.angles)
    # the backward pass uses the angles of its forward pass
    x = x.clone().requires_grad_()
    loss = (physics.A(x) * y).sum()
    want = physics.A_adjoint(y)
    physics.update(angles=angles[:1].expand(2, -1))
    assert len(physics.angles) == 1
    assert torch.allclose(torch.autograd.grad(loss, x)[0], want)


@pytest.mark.parametrize("config", [PARALLEL, FAN])
def test_angles_per_sample(config):
    check_angles_per_sample(config, torch.rand(2, 1, 64, 64))


@pytest.mark.parametrize("config", CASES)
def test_simulation_on_a_finer_grid(config):
    physics = build_physics(config)
    p = physics.pixel_spacing
    x = ball((64, 64), p, (-5 * p, 9 * p), 16 * p)[0]
    batch = Simulator(physics, fine=2)(x, [0])
    y = physics.A(x)
    assert 1e-4 < (batch["y"] - y).norm() / y.norm() < 0.02
    with pytest.raises(ValueError, match="whole number"):
        physics.refine(1.01)


def test_fewer_detectors_truncate():
    x = torch.rand(1, 1, 64, 64)
    full, interior = build_physics(FAN).A(x), build_physics({**FAN, "n_detectors": 35}).A(x)
    assert torch.allclose(interior, full[:, :, 77:112], atol=1e-5)


@pytest.mark.parametrize("name,kind,y_shape", [("ct-fan", "fan", (511, 360)), ("ct-parallel", "parallel", (363, 180))])
def test_geometry_files(name, kind, y_shape):
    physics = build_physics({"type": name, "geometry": f"pd-unet-{kind}"})
    assert (physics.n_detectors, physics.angles.shape[1]) == y_shape and physics.img_size == (256, 256)
    assert torch.allclose(physics.angles, torch.arange(y_shape[1]).float())
    sparse = build_physics({"type": name, "geometry": f"pd-unet-{kind}", "angles": [0, 8]})  # explicit arguments win
    assert sparse.A(torch.full((1, 1, 256, 256), MU))[0, 0, y_shape[0] // 2, 0] == pytest.approx(256 * MU, rel=1e-4)


@pytest.mark.parametrize("config", [PARALLEL, FAN])
def test_inference_mode(config):
    """Lightning validates and predicts in it, and autograd is not available there."""
    physics = build_physics(config)
    y = torch.rand(1, 1, physics.n_detectors, physics.angles.shape[1])
    want = physics.A_adjoint(y), physics.backproject(y), physics.A(physics.A_adjoint(y))
    with torch.inference_mode():
        x = physics.A_adjoint(y)
        assert all(map(torch.equal, want, (x, physics.backproject(y), physics.A(x))))


def test_half_precision_input():
    physics = build_physics(FAN)
    x = torch.rand(1, 1, 64, 64)
    assert torch.allclose(physics.A(x.half()), physics.A(x), rtol=1e-3)


def test_filter_equals_legacy(legacy, monkeypatch):
    """The original filter_sinogram; torch_radon is not installable, and its filter table is a copy of scikit-image's."""
    from skimage.transform.radon_transform import _get_fourier_filter

    class FourierFilters:
        @staticmethod
        def construct_fourier_filter(size, name):
            return _get_fourier_filter(size, name)[:size // 2 + 1, 0]

    monkeypatch.setitem(sys.modules, "torch_radon", types.ModuleType("torch_radon"))
    monkeypatch.setitem(sys.modules, "torch_radon.filtering", types.SimpleNamespace(FourierFilters=FourierFilters))
    legacy("pd-unet-ct")
    original = importlib.import_module("utilities.transforms").filter_sinogram
    y = torch.randn(2, 12, 95)
    for name in ("ramp", "hann"):
        ours, theirs = ct.filter_detector(y, ct.apodised_ramp(95, name), -1) * math.pi / 12, original(y, name)
        assert (ours - theirs).norm() / theirs.norm() < 1e-5


def test_select_views():
    assert select_views(360, 360, "full").tolist() == list(range(360))
    assert select_views(360, 360, "sparse-view", every=16).tolist() == list(range(0, 360, 16))
    assert select_views(720, 360, "limited-angle", degrees=90).tolist() == list(range(180))
    assert select_views(8, 360, "limited-angle", degrees=135, start=270).tolist() == [6, 7, 0]
    assert select_views(8, 180, "limited-view", indices=[5, 1]).tolist() == [5, 1]
    drawn = [select_views(100, 180, "limited-view", count=20, generator=torch.Generator().manual_seed(s)) for s in (1, 1, 2)]
    assert torch.equal(drawn[0], drawn[1]) and not torch.equal(drawn[0], drawn[2]) and len(drawn[0].unique()) == 20
    for wrong in ({"kind": "limited-view", "indices": [8]}, {"kind": "limited-view"}, {"kind": "truncated"},
                  {"kind": "limited-angle", "degrees": 200}):
        with pytest.raises(ValueError):
            select_views(8, 180, **wrong)


@pytest.mark.parametrize("p,I0,sigma_e", [(0.5, 1e5, 0.0), (3.0, 1e5, 10.0), (4.0, 1e5, 60.0)])
def test_noise_variance(p, I0, sigma_e):
    y = torch.full((200_000,), p)
    noisy = ct_noise(y, I0, sigma_e, torch.Generator().manual_seed(0))
    assert float(noisy.var()) == pytest.approx(math.exp(p) / I0 + sigma_e ** 2 * math.exp(2 * p) / I0 ** 2, rel=0.03)
    assert float(noisy.mean()) == pytest.approx(p, abs=1e-3)
    assert torch.equal(noisy, ct_noise(y, I0, sigma_e, torch.Generator().manual_seed(0)))


def test_photon_starvation_stays_finite():
    noisy = ct_noise(torch.full((1000,), 30.0), 1e4, 5.0, torch.Generator().manual_seed(0))
    assert noisy.max() == pytest.approx(math.log(1e4), rel=1e-5)


def test_cone_without_astra(monkeypatch):
    monkeypatch.setitem(sys.modules, "astra", None)
    with pytest.raises(ImportError, match=r"patternenhancer\[cone\]"):
        build_physics(CONE)


@pytest.mark.gpu
@no_cuda
@pytest.mark.parametrize("change", [{}, {"pixel_spacing": 0.7, "detector_spacing": (0.8, 1.1), "source_distance": 45.0}])
def test_cone_fdk_returns_mu_in_place(change):
    physics = build_physics({**CONE, **change}, "cuda")
    p = physics.pixel_spacing
    x, distance = ball((48, 48, 48), p, (4 * p, -5 * p, 9 * p), 13 * p)
    y = physics.A(x.cuda())
    assert y.shape == (1, 1, 90, 120, 150)
    assert float(y.max()) == pytest.approx(2 * 13 * p * MU, rel=0.02)
    reco = physics.init(y)[0, 0].cpu()
    inside = distance < 10 * p
    assert abs(float(reco[inside].mean()) / MU - 1) < 0.02
    # FDK is exact near the plane of the source only; 5 % off there without the cosine weight
    assert (reco[22:26][inside[22:26]] / MU - 1).abs().max() < 0.015
    assert reco[(distance > 17 * p) & (distance < 20 * p)].abs().mean() < 0.03 * MU


@pytest.mark.gpu
@no_cuda
def test_cone_midplane_equals_fan():
    """Same angle sign, detector direction and source position as the 2D operators."""
    fan = {k: CONE[k] for k in ("n_angles", "source_distance", "detector_distance")}
    fan = build_physics({**fan, "type": "ct-fan", "img_size": (48, 48), "n_detectors": 150, "detector_spacing": 1.3}, "cuda")
    cone = build_physics({**CONE, "n_detectors": (91, 150)}, "cuda")
    x = (ball((48, 48), 1, (4, -9), 10)[0] + ball((48, 48), 1, (-8, 3), 6)[0]).cuda()
    y = cone.A(x[:, :, None].expand(-1, -1, 48, -1, -1))[:, :, 45].transpose(-2, -1)
    assert (y - fan.A(x)).norm() / y.norm() < 0.01


@pytest.mark.gpu
@no_cuda
def test_cone_adjoint_and_gradients():
    """ASTRA's pair is not matched: only smooth or non-negative data agree, so white noise is not used here."""
    physics = build_physics(CONE, "cuda")
    x, y = torch.rand(1, 1, 48, 48, 48, device="cuda"), torch.rand(1, 1, 90, 120, 150, device="cuda")
    product = float((physics.A(x) * y).sum())
    assert float((x * physics.A_adjoint(y)).sum()) == pytest.approx(product, rel=1e-3)
    x.requires_grad_()
    assert torch.allclose(torch.autograd.grad((physics.A(x) * y).sum(), x)[0], physics.A_adjoint(y))
    x = ball((48, 48, 48), 1, (4, -5, 6), 13)[0].cuda()
    y = physics.A(x).requires_grad_()
    for f in (physics.A_adjoint, physics.backproject):  # linear: <grad, y> is the function value
        value = (f(y) * x).sum()
        grad = torch.autograd.grad(value, y)[0]
        assert (grad * y).sum().item() == pytest.approx(value.item(), rel=5e-3)


@pytest.mark.gpu
@no_cuda
def test_cone_angles_per_sample():
    check_angles_per_sample(CONE, torch.rand(2, 1, 48, 48, 48, device="cuda"), "cuda")


@pytest.mark.gpu
@no_cuda
def test_cone_simulation_and_geometry_file():
    physics = build_physics({"type": "ct-cone", "geometry": "pd-unet-cone", "n_angles": 8}, "cuda")
    x = ball((128, 128, 128), 1, (5, -7, 9), 30)[0].cuda()
    y = Simulator(physics, fine=2)(x, [0])["y"]
    assert y.shape == (1, 1, 240, 8, 310)
    assert 1e-4 < (y - physics.A(x)).norm() / y.norm() < 0.02
