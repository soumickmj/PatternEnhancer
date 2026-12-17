import numpy as np
import pytest
import torch

from patternenhancer.Engineering.simulate.checks import TOLERANCE
from patternenhancer.Engineering.simulate.patterns import _centre_lines, fixture, make_pattern

SHAPES = [(256, 256), (64, 48), (50, 66), (40, 96)]


def mask(shape=(256, 256), seed=0, **config):
    return make_pattern(config, shape, seed)["mask"].numpy().astype(bool).reshape(shape)


@pytest.fixture
def mrunder(legacy, monkeypatch):
    """mrunder(module, function, seed, ...) runs the original with numpy's random numbers replaced by the port's."""
    legacy("mrunder")

    def run(module, function, seed, *args, **kwargs):
        g = torch.Generator().manual_seed(seed)
        monkeypatch.setattr(np.random, "random", lambda s: torch.rand(s, generator=g, dtype=torch.float64).numpy())
        module = __import__(f"CartesianUndersampling.{module}", fromlist=["_"])
        return getattr(module, function)(*args, **kwargs).astype(bool)

    return run


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_varden1d_equals_original(mrunder, shape, axis):
    fraction = 0.28 if axis < 2 else 0.4  # "both" gives each axis half
    for seed in range(3):
        want = mrunder("VardenMask", "createVardenMask1D", seed, np.zeros(shape), fraction, 0.5, axis)
        got = mask(shape, seed, type="varden1d", fraction=fraction, axis=axis)
        assert np.array_equal(got, want) and 0.1 < want.mean() < 0.7


@pytest.mark.parametrize("shape", SHAPES)
def test_varden2d_equals_original(mrunder, shape):
    want = mrunder("VardenMask", "createVardenMask2D", 5, np.zeros(shape), 0.1, 0.5, centrePercent=0.01)
    assert np.array_equal(mask(shape, 5, type="varden2d", fraction=0.1, centre=0.01), want)


@pytest.mark.parametrize("shape,fraction", [((256, 256), 0.1), ((128, 160), 0.4)])
def test_varden2d_v0_equals_original(mrunder, shape, fraction):
    want = mrunder("VardenMask", "createVardenMask2Dv0", 5, np.zeros(shape), fraction)
    assert np.array_equal(mask(shape, 5, type="varden2d-v0", fraction=fraction), want)


@pytest.mark.parametrize("shape", [*SHAPES, (33, 47)])
def test_deterministic_masks_equal_original(mrunder, shape):
    for axis in (0, 1, 2):
        want = mrunder("UniformMask", "createUniformMask", 0, np.zeros(shape), 5, axis)
        assert np.array_equal(mask(shape, type="uniform", step=5, axis=axis), want)
    for keep, name in (("percent", "Percent"), ("ratio", "Ratio"), ("square", "Square")):
        function = "createCenterMaskPercent" if keep == "percent" else f"createCenter{name}Mask"
        for fraction in (0.0625, 0.25, 0.6):
            want = mrunder("CenterMask", function, 0, np.zeros(shape), fraction)
            assert np.array_equal(mask(shape, type="centre", fraction=fraction, keep=keep), want), (keep, fraction)


def test_highfreq_equals_original_until_its_bug(mrunder):
    """The original is right when its first draw is already under the fraction; otherwise only the centre lines are left."""
    good = 0
    for seed in range(12):
        want = mrunder("HighFrequencyMask", "createHighFreqMask", seed, np.zeros((128, 128)), 0.36, 1.0, 0)
        got = mask((128, 128), seed, type="highfreq", fraction=0.36, amplitude=1.0)
        if want.mean() > 8 / 128:
            good += 1
            assert np.array_equal(got, want)
        else:
            assert 0.36 * 0.75 < got.mean() <= 0.36
    assert 0 < good < 12


def test_fixtures():
    """Regenerated where the rule is deterministic; the same centre lines and the stopping rule where it is not."""
    assert np.array_equal(mask(type="uniform", step=4), fixture("1DUniform4step28per")["mask"])
    assert np.array_equal(mask((720, 720), type="uniform", step=10), fixture("MRA-Uniform10")["mask"])
    for percent in (5, 10, 15, 30):
        for name in (f"1DVarden{percent:02}", f"2DVarden{percent:02}"):
            original = fixture(name)["mask"]
            assert np.array_equal(mask(type="fixture", name=name), original)
            assert percent / 100 * 0.75 < original.mean() <= percent / 100
        lines = fixture(f"1DVarden{percent:02}")["mask"].all(1)
        assert lines[_centre_lines(256)].all() and np.flatnonzero(_centre_lines(256)).tolist() == list(range(124, 132))
    with pytest.raises(ValueError, match="the image is"):
        mask((128, 128), type="fixture", name="1DVarden30")


@pytest.mark.parametrize("name,fraction", [("MRA-Varden2D05", 0.05), ("MRA-Varden2D10", 0.1)])
def test_varden2d_v0_has_the_density_of_the_mra_fixtures(name, fraction):
    """The 256 x 256 files 2DVarden* do not: at 20 to 25 pixels from the centre they hold 0.51 to 0.63, this density 0.94."""
    r = np.hypot(*(np.mgrid[:720, :720] - 360))
    original, ours = fixture(name)["mask"], mask((720, 720), type="varden2d-v0", fraction=fraction)
    assert original[r < 20].all() and ours[r < 20].all()
    for inner, outer in zip((20, 25, 30, 40, 60, 120), (25, 30, 40, 60, 120, 240)):
        ring = (r >= inner) & (r < outer)
        assert ours[ring].mean() == pytest.approx(original[ring].mean(), abs=0.06)


@pytest.mark.parametrize("config", [
    {"type": "varden1d"}, {"type": "varden2d"}, {"type": "varden2d-v0"}, {"type": "highfreq"}, {"type": "poisson"},
    {"type": "centre"}], ids=lambda c: c["type"])
@pytest.mark.parametrize("fraction", [0.1, 0.18])
def test_fraction(config, fraction):
    for seed in range(5 if config["type"] != "poisson" else 2):
        got = mask(seed=seed, fraction=fraction, **config).mean()
        if config["type"] == "poisson":
            assert got == round(fraction * 256**2) / 256**2
        else:
            assert fraction * (1 - TOLERANCE.get(config["type"], 0.05)) <= got <= fraction


@pytest.mark.parametrize("n", [256, 218])
@pytest.mark.parametrize("accel,centre", [(4, 0.08), (8, 0.04)])
def test_fastmri_lines(n, accel, centre):
    low = round(n * centre)
    first = (n - low + 1) // 2
    for seed in range(5):
        random = mask((64, n), seed, type="random", accel=accel, centre=centre)
        spaced = mask((64, n), seed, type="equispaced", accel=accel, centre=centre)
        for m in (random, spaced):
            assert (m == m[:1]).all() and m[0, first:first + low].all()
        assert random[0].sum() == round(n / accel) and abs(spaced[0].sum() - n / accel) <= 1
        gaps = np.diff(np.flatnonzero(spaced[0, :first - 1]))
        spacing = accel * (low - n) / (low * accel - n)
        assert set(gaps) <= {int(np.floor(spacing)), int(np.ceil(spacing))}
    assert not np.array_equal(random, mask((64, n), 0, type="random", accel=accel, centre=centre))


def test_poisson_keeps_its_distance():
    m = mask((128, 128), 3, type="poisson", fraction=0.12)
    r = np.hypot(*(np.mgrid[:128, :128] / 64 - 1))
    assert m[r ** 2 <= 4 * 0.005 / np.pi].all()
    points = np.argwhere(m & (r > 0.1))
    distance = np.hypot(*(points[:, None] - points[None]).transpose(2, 0, 1)) + 1e9 * np.eye(len(points))
    radius = r[tuple(points.T)]
    nearest = distance.min(1)
    edge, inner = nearest[radius > 0.9], nearest[radius < 0.3]
    assert edge.min() >= 3 and np.median(edge) > 1.5 * np.median(inner)  # plain random points have neighbours at 1
    assert m[r < 0.3].mean() > 3 * m[r > 0.9].mean()


def test_poisson_pool_is_a_fixed_set():
    first, *others = (mask((48, 48), s, type="poisson", fraction=0.2, pool=3) for s in range(20))
    distinct = {m.tobytes() for m in (first, *others)}
    assert len(distinct) == 3 and np.array_equal(first, mask((48, 48), 0, type="poisson", fraction=0.2, pool=3))
    one = make_pattern({"type": "poisson", "fraction": 0.2, "pool": 1}, (48, 48), 0)
    one["extra"] = None  # what the simulator does with coil maps must not reach the stored set
    assert make_pattern({"type": "poisson", "fraction": 0.2, "pool": 1}, (48, 48), 1).keys() == {"mask"}


@pytest.mark.parametrize("config", [
    {"type": "varden1d", "fraction": 0.02}, {"type": "varden1d", "fraction": 0.9}, {"type": "varden2d-v0", "fraction": 0.05},
    {"type": "varden2d", "fraction": 0.004}, {"type": "random", "accel": 20}, {"type": "centre", "fraction": 1e-5},
    {"type": "poisson", "fraction": 30}])
def test_impossible_fractions_are_refused(config):
    with pytest.raises(ValueError):
        mask(**config)


def test_seed_decides_and_the_global_generator_is_untouched():
    state = torch.get_rng_state()
    for config in ({"type": "varden1d", "fraction": 0.2}, {"type": "varden2d", "fraction": 0.2}, {"type": "random", "accel": 4},
                   {"type": "equispaced", "accel": 8, "centre": 0.04}, {"type": "poisson", "fraction": 0.2}):
        a, b, *others = (mask((64, 64), s, **config) for s in (1, 1, 2, 3, 4))
        assert np.array_equal(a, b) and any(not np.array_equal(a, o) for o in others)
    assert torch.equal(state, torch.get_rng_state())


def test_dynamic_and_3d_masks_fit_the_operators():
    from patternenhancer.Engineering.physics import build_physics

    config = {"type": "random", "accel": 4}
    frames = make_pattern({"type": "dynamic", "frame": config}, (5, 32, 48), 0)["mask"]
    assert frames.shape == (1, 5, 32, 48) and torch.allclose(frames.mean((-2, -1)), torch.tensor(0.25))
    assert not torch.equal(frames[:, 0], frames[:, 1])
    physics = build_physics({"type": "cartesian", "img_size": (32, 48)})
    physics.update(mask=torch.stack([frames, frames]))
    assert physics.A(torch.ones(2, 1, 5, 32, 48)).shape == (2, 1, 5, 32, 48)

    masks = torch.stack([make_pattern(config, (8, 32, 48), s)["mask"] for s in (0, 1)])
    physics = build_physics({"type": "cartesian3d", "img_size": (8, 32, 48)})
    physics.update(mask=masks)
    y = physics.A(torch.randn(2, 1, 8, 32, 48))
    for i in range(2):  # each sample its own mask, the same on every slice
        assert torch.equal(y[i, 0] != 0, masks[i].bool()[0].expand(8, -1, -1))
    with pytest.raises(ValueError, match="per frame"):
        make_pattern({"type": "dynamic", "frame": {"type": "golden-angle", "spokes": 4}}, (5, 32, 32), 0)


def test_trajectories():
    om = make_pattern({"type": "golden-angle", "spokes": 30}, (256, 256), 0)["om"]
    original = make_pattern({"type": "fixture", "name": "Radial30spGA"}, (256, 256), 0)["om"]
    assert om.shape == (2, 30 * 512) and (om - original).abs().max() < 1e-5
    turned = make_pattern({"type": "golden-angle", "spokes": 30, "offset": 30 * 111.246117975}, (256, 256), 0)["om"]
    sixty = make_pattern({"type": "fixture", "name": "Radial60spGA"}, (256, 256), 0)["om"]
    assert (turned - sixty[:, 30 * 512:]).abs().max() < 1e-4
    assert make_pattern({"type": "equidistant", "spokes": 4}, (32, 32), 0)["om"].shape == (2, 4 * 64)
    assert make_pattern({"type": "spiral", "arms": 4, "turns": 4}, (32, 32), 0)["om"].abs().max() <= torch.pi + 1e-5
    with pytest.raises(ValueError, match="samples per spoke"):
        make_pattern({"type": "fixture", "name": "Radial30spGA"}, (128, 128), 0)


def test_ct_views():
    common = {"n_angles": 180, "arc": 360}
    angles = {kind: make_pattern({"type": kind, **common, **args}, (64, 64), 0)["angles"] for kind, args in {
        "full": {}, "sparse-view": {"every": 10}, "limited-angle": {"degrees": 90, "start": 20},
        "limited-view": {"indices": [3, 50]}}.items()}
    assert torch.allclose(angles["full"], torch.arange(180) * 2.0)
    assert torch.allclose(angles["sparse-view"], torch.arange(0, 360, 20.0))
    assert torch.allclose(angles["limited-angle"], torch.arange(20, 110, 2.0))
    assert angles["limited-view"].tolist() == [6, 100]
    drawn = [make_pattern({"type": "limited-view", "count": 9, **common}, (64, 64), s)["angles"] for s in (0, 0, 1)]
    assert torch.equal(drawn[0], drawn[1]) and not torch.equal(drawn[0], drawn[2]) and len(drawn[0]) == 9
