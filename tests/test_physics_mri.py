import math

import pytest
import torch

from patternenhancer.Engineering import dc
from patternenhancer.Engineering.physics.base import build_physics
from patternenhancer.Engineering.physics.fft import fftc
from patternenhancer.Engineering.physics.multicoil import espirit, simulate_coil_maps
from patternenhancer.Engineering.physics.nufft import radial_trajectory, spiral_trajectory
from patternenhancer.Engineering.physics.radial_sinogram import kspace_to_sinogram, sinogram_to_kspace, view_angles
from patternenhancer.Engineering.simulate.patterns import fixture


def blobs(size, fine=1):
    """Gaussian blobs without any symmetry, at the same place on every grid: pixel i is at (i + 0.5) / fine - 0.5."""
    if len(size) == 3:
        z = (torch.arange(size[0] * fine) + 0.5) / fine - 0.5 - size[0] // 2
        return blobs(size[1:], fine)[:, :, None] * torch.exp(-((z - 1) / 2) ** 2 / 2).view(-1, 1, 1)
    h, w = (((torch.arange(n * fine) + 0.5) / fine - 0.5 - n // 2) / n for n in size)
    out = 0
    for height, row, column, width in ((1, 0, 0, 0.1), (0.7, -0.2, 0.1, 0.05), (0.5, 0.05, -0.25, 0.06)):
        out = out + height * torch.exp(-((h[:, None] - row) ** 2 + (w - column) ** 2) / (2 * width ** 2))
    return out[None, None]


def error(a, b):
    return float((a - b).norm() / b.norm())


def cnoise(*shape):
    return torch.randn(*shape, dtype=torch.cfloat, generator=torch.Generator().manual_seed(0))


CONFIGS = {
    "multicoil": {"type": "multicoil", "img_size": (16, 18), "mask": torch.rand(16, 18) > 0.5, "coil_maps": 4},
    "multicoil 3d": {"type": "multicoil", "img_size": (16, 16, 18), "mask": torch.rand(16, 16, 18) > 0.5, "coil_maps": 4},
    "nufft": {"type": "nufft", "img_size": (16, 18), "om": radial_trajectory(18, 7)},
    "nufft coils": {"type": "nufft", "img_size": (16, 18), "om": spiral_trajectory(18, 2, 4), "coil_maps": 4},
    "stack-of-stars": {"type": "stack-of-stars", "img_size": (16, 16, 18), "om": radial_trajectory(18, 7),
                       "mask": torch.arange(16) % 3 > 0},
}


@pytest.mark.parametrize("name", CONFIGS)
def test_adjoint_and_fine_grid(name):
    physics = build_physics(CONFIGS[name])
    size = physics.img_size
    assert physics.relative_adjoint_error(cnoise(1, 1, *size)) < 1e-5
    finer = physics.refine(2)
    assert finer.relative_adjoint_error(cnoise(1, 1, *(2 * n for n in size))) < 1e-5
    # the same object on both grids has the same k-space: scale, centre and (interpolated) coil maps agree
    assert error(finer.A(blobs(size, 2)), physics.A(blobs(size))) < 0.02


@pytest.mark.parametrize("n", [32, 33])
@pytest.mark.parametrize("name,depth", [("multicoil", ()), ("multicoil", (16,)), ("nufft", ()), ("stack-of-stars", (16,))])
def test_fine_grid_does_not_shift_the_image(name, depth, n):
    size, centre = (*depth, n, n), (7.2,) * len(depth) + (15.3, 13.6)

    def blob(fine):
        axes = [torch.exp(-(((torch.arange(m * fine) + 0.5) / fine - 0.5 - c) / 2) ** 2 / 2) for m, c in zip(size, centre)]
        return math.prod(torch.meshgrid(*axes, indexing="ij"))[None, None]

    physics = build_physics({"type": name, "img_size": size, **({"coil_maps": 4} if name == "multicoil" else {})})
    x0 = physics.init(physics.refine(2).A(blob(2))).real[0, 0]
    x0 = x0 * (x0 > 0.05 * x0.max())  # the constant background of the radial density would pull the centre of mass
    for axis, c in enumerate(centre):
        profile = x0.movedim(axis, 0).flatten(1).sum(1)
        assert abs(float((profile * torch.arange(size[axis])).sum() / profile.sum()) - c) < 0.02


def test_multicoil_equals_deepinv():
    from deepinv.physics import MultiCoilMRI

    ours, x = build_physics(CONFIGS["multicoil"]), cnoise(2, 1, 16, 18)
    theirs = MultiCoilMRI(mask=ours.mask[0, 0], coil_maps=ours.coil_maps, img_size=(16, 18))
    y = theirs.A(torch.cat([x.real, x.imag], 1))
    assert torch.allclose(ours.A(x), torch.complex(y[:, 0], y[:, 1]), atol=1e-6)
    back = theirs.A_adjoint(y)
    assert torch.allclose(ours.init(ours.A(x))[:, 0], torch.complex(back[:, 0], back[:, 1]), atol=1e-6)


def test_multicoil_without_maps_is_an_error():
    with pytest.raises(ValueError, match="coil_maps"):
        build_physics({"type": "multicoil", "img_size": (16, 18)}).A(cnoise(1, 1, 16, 18))


def test_coil_maps_equal_mrunder(legacy):
    legacy("mrunder")
    from utils.Coils import generateBirdcageCSM

    assert torch.allclose(simulate_coil_maps((16, 20), 6), torch.from_numpy(generateBirdcageCSM((16, 20), 6)), atol=1e-5)


def test_coil_maps_are_seeded():
    maps = simulate_coil_maps((8, 16, 18), 5, seed=3)
    assert torch.equal(maps, simulate_coil_maps((8, 16, 18), 5, seed=3))
    assert not torch.allclose(maps, simulate_coil_maps((8, 16, 18), 5, seed=4), atol=1e-2)
    assert torch.allclose(maps.abs().square().sum(0), torch.ones(8, 16, 18))


@pytest.mark.parametrize("size,calib,kernel", [((32, 36), 20, 5), ((16, 18, 20), 12, 4)])
def test_espirit_finds_the_simulated_maps(size, calib, kernel):
    maps, x = simulate_coil_maps(size, 5, seed=1), blobs(size)
    estimate = espirit(build_physics({"type": "multicoil", "img_size": size, "coil_maps": maps}).A(x), calib, kernel)[0]
    inside = x[0, 0] > 0.2
    assert (estimate.conj() * maps).sum(0).abs()[inside].min() > 0.99  # equal up to one phase per pixel
    reference = maps * torch.exp(-1j * maps[:1].angle())
    assert (estimate - reference).abs()[:, inside].max() < 0.1


@pytest.mark.parametrize("name,spokes", [("Radial30spGA", 30), ("Radial60spGA", 60)])
def test_radial_equals_the_fixtures(name, spokes):
    file, om = fixture(name), radial_trajectory(256, spokes)
    assert torch.allclose(om, torch.from_numpy(file["om"]).float().T, atol=1e-6)
    physics = build_physics({"type": "nufft", "img_size": (256, 256), "om": om, "legacy_dcf": True})
    dcf = torch.from_numpy(file["dcf"]).float()
    assert torch.allclose(physics.density[0, 0] * (511 / 256) ** 2, dcf, atol=1e-4)


def test_nufft_on_the_cartesian_grid_is_the_fft():
    """Fixes axis order, sign, centre and scale."""
    h, w = ((torch.arange(n) - n // 2) * 2 * math.pi / n for n in (16, 18))
    om = torch.stack([g.flatten() for g in torch.meshgrid(h, w, indexing="ij")])
    x = cnoise(2, 1, 16, 18)
    assert error(build_physics({"type": "nufft", "img_size": (16, 18), "om": om}).A(x), fftc(x).flatten(2)) < 1e-4


@pytest.mark.parametrize("om,limit", [
    (None, 0.01), (radial_trajectory(36, 72), 0.01), (radial_trajectory(36, 100, offset=20.0), 0.01),
    (spiral_trajectory(36, 6, 4), 0.1)], ids=["equidistant", "golden-angle", "offset", "spiral"])
@pytest.mark.parametrize("size", [(32, 36), (36, 30)])
def test_fully_sampled_init_is_the_image(om, limit, size):
    """Also the orientation: the object has no symmetry."""
    physics, x = build_physics({"type": "nufft", "img_size": size, "om": om}), blobs(size)
    assert error(physics.init(physics.A(x)), x) < limit


def test_nufft_parameters_per_sample():
    """Every sample has its own trajectory and coils, and the density follows them."""
    oms = torch.stack([radial_trajectory(18, 9), radial_trajectory(18, 9, offset=50.0)])
    maps = torch.stack([simulate_coil_maps((16, 18), 3, seed) for seed in (1, 2)])
    batched, x = build_physics({"type": "nufft", "img_size": (16, 18)}), cnoise(2, 1, 16, 18)
    batched.init(batched.A(x))
    batched.update(om=oms, coil_maps=maps)
    both = batched.init(batched.A(x))
    for i in range(2):
        one = build_physics({"type": "nufft", "img_size": (16, 18), "om": oms[i], "coil_maps": maps[i]})
        assert error(both[i:i + 1], one.init(one.A(x[i:i + 1]))) < 1e-5


def test_density_is_kept_for_the_same_trajectory():
    om = spiral_trajectory(18, 3, 4)
    physics = build_physics({"type": "nufft", "img_size": (16, 18), "om": om})
    density = physics.density
    physics.update(om=torch.stack([om, om]))
    assert physics.density is density and physics.om.shape[0] == 1
    physics.update(om=spiral_trajectory(18, 3, 4, offset=10.0)[None])
    assert physics.density is not density


def test_nufft_rejects_a_bad_trajectory():
    physics = build_physics({"type": "nufft", "img_size": (16, 18)})
    for om in (radial_trajectory(18, 5)[None] * 2, radial_trajectory(18, 5).T[None]):
        with pytest.raises(ValueError, match="trajectory"):
            physics.update(om=om)


def test_stack_of_stars_is_radial_per_partition():
    physics, x = build_physics(CONFIGS["stack-of-stars"]), cnoise(2, 1, 16, 16, 18)
    plane, y = build_physics(CONFIGS["nufft"]), physics.A(x)
    for i, k in enumerate(fftc(x, (-3,)).unbind(2)):
        assert error(y[:, :, i], plane.A(k)) < 1e-5 if i % 3 else y[:, :, i].abs().max() == 0
    full, x = build_physics({"type": "stack-of-stars", "img_size": (16, 32, 36)}), blobs((16, 32, 36))
    assert error(full.init(full.A(x)), x) < 0.01


# ---------------------------------------------------------------- radial as sinogram
@pytest.mark.parametrize("size", [(32, 32), (33, 30)])
@pytest.mark.parametrize("kind", ["equidistant", "golden-angle"])
def test_sinogram_of_the_spokes_is_the_ct_projection(size, kind):
    ct, x = build_physics({"type": "radial-sinogram", "img_size": size, "spokes": 40, "kind": kind}), blobs(size)
    om = radial_trajectory(max(size), 40, kind)[None]
    k = build_physics({"type": "nufft", "img_size": size, "om": om}).A(x)
    sinogram = kspace_to_sinogram(k, om, size, ct.n_detectors)
    assert error(sinogram, ct.A(x)) < 0.02
    assert torch.allclose(view_angles(om) % 360, ct.angles % 360, atol=1e-3)
    assert error(sinogram_to_kspace(sinogram, om, size), k) < 2e-3


def test_radial_sinogram_operator():
    physics = build_physics({"type": "radial-sinogram", "img_size": (256, 256)})
    assert (physics.n_detectors, physics.angles.shape) == (363, (1, 512))
    physics, x = build_physics({"type": "radial-sinogram", "img_size": (32, 32)}), blobs((32, 32))
    assert physics.relative_adjoint_error(x) < 1e-4
    assert error(physics.init(physics.A(x)), x) < 0.15  # the Hann filter blurs
    assert error(physics.refine(2).A(blobs((32, 32), 2)), physics.A(x)) < 0.02


# ---------------------------------------------------------------- data consistency
@pytest.mark.parametrize("name", ["multicoil", "multicoil 3d"])
def test_hard_cartesian_multicoil(name):
    physics = build_physics(CONFIGS[name])
    x, out = cnoise(2, 1, *physics.img_size), torch.rand(2, 1, *physics.img_size)
    y = physics.A(x)
    assert error(dc.hard(x, y, physics), x) < 1e-5
    coils = physics.mask * y + (1 - physics.mask) * fftc(physics.coil_maps * out, physics.dims)
    assert error(dc.hard(out, y, physics), physics.backproject(coils)) < 1e-5


@pytest.mark.parametrize("kind,spokes", [("golden-angle", 1), ("golden-angle", 11), ("equidistant", 9)])
@pytest.mark.parametrize("coils", [None, 4])
def test_hard_radial(kind, spokes, coils):
    size, om = (32, 36), radial_trajectory(36, spokes, kind, offset=30.0)
    physics = build_physics({"type": "nufft", "img_size": size, "om": om, "coil_maps": coils})
    x, network = blobs(size), blobs(size).roll((2, 1), (-2, -1))
    y = physics.A(x)
    full = physics.fully_sampled()
    assert full.om.shape[-1] == 72 * 72 and torch.allclose(full.om[..., :om.shape[-1]], physics.om)
    angles = view_angles(full.om)[0] % 180
    assert angles.sort().values.diff().max() < 6  # no gap: 72 different directions
    if kind == "golden-angle":
        assert torch.allclose(full.om[0], radial_trajectory(36, 72, offset=30.0), atol=1e-5)
    assert error(dc.hard(x, y, physics), x) < 0.01  # intensities are kept
    k = full.A(network)
    k[..., :y.shape[-1]] = y
    out = dc.hard(network, y, physics)
    assert error(out, full.init(k)) < 1e-5
    assert error(out, x) < error(network, x)


def test_hard_stack_of_stars():
    physics = build_physics({**CONFIGS["stack-of-stars"], "img_size": (16, 32, 36), "om": radial_trajectory(36, 20)})
    x = blobs((16, 32, 36))
    network, y = x.roll(2, -1), physics.A(x)
    assert error(dc.hard(x, y, physics), x) < 0.01
    assert error(dc.hard(network, y, physics), x) < error(network, x)


def test_hard_refuses_what_it_cannot_do():
    physics, x = build_physics({**CONFIGS["nufft coils"]}), cnoise(1, 1, 16, 18)
    with pytest.raises(ValueError, match="soft"):
        dc.hard(x, physics.A(x), physics)
    physics = build_physics({"type": "radial-sinogram", "img_size": (16, 16)})
    with pytest.raises(TypeError, match="soft"):
        dc.hard(x.real, None, physics)


def test_soft_cartesian_has_a_closed_form():
    mask = torch.rand(16, 18) > 0.5
    physics = build_physics({"type": "cartesian", "img_size": (16, 18), "mask": mask})
    y, out = physics.A(cnoise(2, 1, 16, 18)), torch.rand(2, 1, 16, 18)
    want = physics.backproject((3 * y + fftc(out)) / (3 * physics.mask + 1))
    assert error(dc.soft(out, y, physics, 3.0), want) < 1e-4


@pytest.mark.parametrize("name", CONFIGS)
def test_soft_solves_the_normal_equations(name):
    physics = build_physics(CONFIGS[name])
    y, out = physics.A(cnoise(2, 1, *physics.img_size)), torch.rand(2, 1, *physics.img_size)
    x = dc.soft(out, y, physics, 0.5)
    assert error(x + 0.5 * physics.A_adjoint(physics.A(x)), out + 0.5 * physics.A_adjoint(y)) < 1e-3


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@pytest.mark.parametrize("name", CONFIGS)
def test_cuda_equals_cpu(name):
    cpu, gpu = build_physics(CONFIGS[name]), build_physics(CONFIGS[name], "cuda")
    x = cnoise(2, 1, *cpu.img_size)
    y = cpu.A(x)
    assert error(gpu.A(x.cuda()).cpu(), y) < 1e-4
    assert error(gpu.init(y.cuda()).cpu(), cpu.init(y)) < 1e-3
    fine = blobs(cpu.img_size, 2)
    assert error(gpu.refine(2).A(fine.cuda()).cpu(), cpu.refine(2).A(fine)) < 1e-4


def test_shifted_ramp_equals_the_mra_fixture():
    from patternenhancer.Engineering.simulate.patterns import fixture

    f = fixture("MRA-RadialGA30sp")
    op = build_physics({"type": "nufft", "img_size": (720, 720), "om": torch.from_numpy(f["om"].T.copy()).float(),
                        "legacy_dcf": "shifted"})
    ours, stored = op.density.flatten().double(), torch.from_numpy(f["dcf"])
    assert torch.allclose(ours / ours.sum(), stored / stored.sum(), rtol=1e-4)


@pytest.mark.gpu
def test_espirit_on_cuda_gives_the_true_maps():
    """16 coils and 102 400 pixels: cuSOLVER first refused the batch, then gave vectors of norm 1.4 in some pixels."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    x = torch.ones(1, 1, 320, 320, dtype=torch.cfloat)
    true = simulate_coil_maps([320, 320], 16, seed=0)
    maps = espirit(fftc(x * true).cuda())[0].cpu()
    true = true.reshape(maps.shape)
    inside = (slice(None), slice(16, -16), slice(16, -16))
    assert (maps.abs() - true.abs())[inside].abs().max() < 0.03
    assert (maps.abs().square().sum(0) - 1)[inside[1:]].abs().max() < 1e-4