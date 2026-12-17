import json
import math

import numpy as np
import pytest
import torch
import yaml

from patternenhancer.Engineering.datasets.phantom import Phantom
from patternenhancer.Engineering.physics import build_physics
from patternenhancer.Engineering.physics.fft import fftc
from patternenhancer.Engineering.simulate import Simulator
from patternenhancer.Engineering.simulate.checks import CheckFailed, run_checks
from patternenhancer.Engineering.simulate.patterns import fixture, make_pattern
from patternenhancer.Engineering.simulate.phase import synthetic_phase
from patternenhancer.Engineering.simulate.simulator import _upsample


def phantoms(*size, n=2):
    data = Phantom(size)
    return torch.stack([data[i]["x"] for i in range(n)])


def error(a, b):
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("size", [(64, 48), (33, 35), (8, 32, 32)])
@pytest.mark.parametrize("physics", [
    {"type": "cartesian"}, {"type": "multicoil", "coil_maps": 4}, {"type": "sr-kspace", "factor": 1}], ids=lambda c: c["type"])
def test_full_sampling_gives_the_ground_truth(physics, size):
    """Guards against a shifted or blurred finer grid: interpolating with half-pixel centres cost 9.5 % on IXI slices."""
    if physics["type"] == "cartesian" and len(size) == 3:
        physics = {"type": "cartesian3d"}
    x = phantoms(*size)
    for image in (x, x * torch.exp(1j * x)):
        out = Simulator({**physics, "img_size": size}, fine=2.0)(image, [0, 1])
        assert error(out["x0"], image) < 1e-5


@pytest.mark.parametrize("size", [(32, 40), (12, 16, 20)])
def test_finer_pixels_average_to_the_coarse_ones(size):
    x = phantoms(*size) * 2000 - 1000
    for factor in (2, 3):
        fine = _upsample(x, factor)
        assert fine.shape[2:] == tuple(factor * n for n in size)
        assert torch.allclose(torch.nn.functional.interpolate(fine, size=size, mode="area"), x, atol=0.02)
        assert error(torch.nn.functional.interpolate(x, scale_factor=factor, mode="nearest"), fine) > 1e-3  # not just copies


def test_denoising_needs_no_finer_grid():
    x = phantoms(16, 16)
    assert torch.equal(Simulator({"type": "identity"})(x, [0, 1])["y"], x)


def test_ct_is_not_simulated_with_the_models_operator():
    x = phantoms(64, 64) * 0.02
    config = {"type": "ct-parallel", "img_size": (64, 64), "n_angles": 60, "n_detectors": 95}
    pattern = {"type": "sparse-view", "n_angles": 60, "arc": 180, "every": 4}
    out, crime = (Simulator(config, pattern, legacy=legacy)(x, [0, 1]) for legacy in (False, True))
    assert out["y"].shape == (2, 1, 95, 15) and out["params"]["angles"].shape == (2, 15)
    assert 1e-4 < error(out["y"], crime["y"]) < 0.02
    physics = build_physics(config)
    physics.update(**crime["params"])
    assert torch.equal(crime["y"], physics.A(x))


def rms(x):
    return float(x.abs().square().mean().sqrt())


SAMPLINGS = {
    "full": ({"type": "cartesian"}, None), "lines": ({"type": "cartesian"}, {"type": "random", "accel": 4}),
    "centre": ({"type": "cartesian"}, {"type": "centre", "fraction": 0.05}),
    "highfreq": ({"type": "cartesian"}, {"type": "highfreq", "fraction": 0.25}),
    "coils": ({"type": "multicoil", "coil_maps": 6}, {"type": "random", "accel": 4}),
    "spokes 10": ({"type": "nufft"}, {"type": "golden-angle", "spokes": 10}),
    "spokes 60": ({"type": "nufft"}, {"type": "golden-angle", "spokes": 60}),
    "spiral": ({"type": "nufft"}, {"type": "spiral", "arms": 8, "turns": 4}),
    "sr-kspace": ({"type": "sr-kspace", "factor": 2}, None), "sr-image": ({"type": "sr-image", "factor": 2}, None),
    "identity": ({"type": "identity"}, None)}


@pytest.mark.parametrize("name", SAMPLINGS)
def test_noise_per_sample_does_not_depend_on_the_operator(name):
    physics, pattern = SAMPLINGS[name]
    if physics["type"] != "identity":
        physics = {**physics, "img_size": (64, 64)}
    x = phantoms(64, 64) * torch.tensor([1.0, 0.1]).view(2, 1, 1, 1)  # each sample has its own level
    noisy, clean = (Simulator(physics, pattern, noise)(x, [1, 2])["y"] for noise in ({"type": "gaussian", "snr_db": 25}, None))
    for image, noise in zip(x, noisy - clean):
        assert rms(noise[noise != 0]) == pytest.approx(10 ** -1.25 * rms(image), rel=0.07)


@pytest.mark.parametrize("physics,want", [
    ({"type": "cartesian"}, 1.0), ({"type": "multicoil", "coil_maps": 6}, 1.0),
    # 2N spokes of 2N samples average the noise; the density compensation (a ramp) makes it blue
    ({"type": "nufft"}, math.pi / (4 * math.sqrt(3)))], ids=["cartesian", "multicoil", "radial"])
def test_noise_per_pixel_of_a_fully_sampled_image(physics, want):
    x = phantoms(64, 64)[:1].to(torch.cfloat)
    noisy, clean = (Simulator({**physics, "img_size": (64, 64)}, None, noise)(x, [1])["x0"]
                    for noise in ({"type": "gaussian", "snr_db": 25}, None))
    assert rms(noisy - clean) == pytest.approx(want * 10 ** -1.25 * rms(x), rel=0.05)


@pytest.mark.parametrize("own_mask", [True, False])
def test_gaussian_noise(own_mask):
    """The right level, only on sampled entries (also when the operator brings the mask), and a function of the seed alone."""
    x, lines = phantoms(64, 64, n=3), {"type": "random", "accel": 4}
    mask = make_pattern(lines, (64, 64), 7)["mask"]
    physics = {"type": "cartesian", "img_size": (64, 64), **({"mask": mask} if own_mask else {})}
    simulator = Simulator(physics, None if own_mask else lines, {"type": "gaussian", "snr_db": 20})
    out = simulator(x, [5, 6, 5])
    sampled = simulator.physics.mask.expand(3, 1, 64, 64).bool()
    noise = out["y"] - sampled * fftc(x.to(torch.cfloat))
    assert (noise[~sampled] == 0).all()
    for i in range(3):
        assert float(noise[i][sampled[i]].abs().square().mean().sqrt()) == pytest.approx(0.1 * rms(x[i]), rel=0.1)
    alone = simulator(x[2:], [5])
    assert torch.allclose(alone["y"][0], out["y"][2]) and not torch.allclose(noise[0], noise[1])


def test_ct_noise():
    x = torch.zeros(1, 1, 64, 64)
    config = {"type": "ct-parallel", "img_size": (64, 64), "n_angles": 90, "n_detectors": 95}
    y = Simulator(config, None, {"type": "ct", "I0": 1e4, "sigma_e": 100.0})(x, [0])["y"]
    assert abs(float(y.mean())) < 1e-3
    assert float(y.std()) == pytest.approx(math.sqrt(1e4 + 100**2) / 1e4, rel=0.05)


def test_synthetic_phase():
    x = phantoms(64, 48)
    state = torch.get_rng_state()
    simulator = Simulator({"type": "cartesian", "img_size": (64, 48)}, phase={})
    out = simulator(x, [1, 2])
    assert torch.equal(state, torch.get_rng_state())
    assert out["x"].is_complex() and torch.allclose(out["x"].abs(), x, atol=1e-6)
    assert error(out["x0"], out["x"]) < 1e-5
    assert torch.equal(out["x"][1:], simulator(x[1:], [2])["x"])
    a, b = (synthetic_phase((64, 48), torch.Generator().manual_seed(s)) for s in (1, 2))
    assert (a - b).std() > 0.1
    for phase in (a, b):
        assert 0.5 < phase.max() - phase.min() <= 2 * (math.pi + 1)
        assert max(float(phase.diff(dim=d).abs().max()) for d in (0, 1)) < 0.5  # smooth: far from wrapping between pixels
    assert synthetic_phase((6, 16, 16), torch.Generator().manual_seed(0), b0=0.0, polynomial=0.0).std() < 1e-6


def test_simulated_coils():
    out = Simulator({"type": "multicoil", "img_size": (32, 32)}, {"type": "random", "accel": 2}, coils={"coils": 6})(
        phantoms(32, 32), [1, 2])
    maps = out["params"]["coil_maps"]
    assert out["y"].shape == (2, 6, 32, 32) and maps.shape == (2, 6, 32, 32)
    assert torch.allclose(maps.abs().square().sum(1), torch.ones(2, 32, 32)) and not torch.allclose(maps[0], maps[1])


# ---- legacy mode against MRUnder ----

@pytest.mark.parametrize("name", ["1DVarden30", "2DVarden10", "1DUniform4step28per"])
def test_legacy_cartesian_input_equals_mrunder(legacy, name):
    legacy("mrunder")
    from CartesianUndersampling.Perform import performUndersampling

    x = phantoms(256, 256)
    original = np.abs(performUndersampling(x[:, 0].permute(1, 2, 0).numpy(), fixture(name)["mask"].astype(float)))
    out = Simulator({"type": "cartesian", "img_size": (256, 256)}, {"type": "fixture", "name": name},
                    {"type": "gaussian", "snr_db": 10}, legacy=True)(x, [0, 1])
    ours = out["x0"].abs()[:, 0].permute(1, 2, 0).numpy()
    assert np.abs(ours - original).max() < 1e-5 and np.abs(ours / ours.max() - original / original.max()).max() < 1e-5


@pytest.mark.parametrize("size", [(64, 64), (64, 48)])
def test_legacy_wopad_input_equals_mrunder(legacy, size):
    """The centre crop without zero-padding, N/M times too bright, as in the Centre6p25MaskWoPad folders."""
    legacy("mrunder")
    from CartesianUndersampling.CenterMask import createCenterRatioMask
    from CartesianUndersampling.Perform import performUndersampling

    x = phantoms(*size)
    mask = createCenterRatioMask(np.zeros(size), 0.0625)
    original = np.abs(performUndersampling(x[:, 0].permute(1, 2, 0).numpy(), mask, zeropad=False))
    out = Simulator({"type": "sr-kspace", "img_size": size, "fraction": 0.0625, "legacy_scale": True}, legacy=True)(x, [0, 1])
    ours = out["y"][:, 0].permute(1, 2, 0).numpy()
    assert ours.shape == original.shape == (16, size[1] // 4, 2)
    assert np.abs(ours - original).max() < 1e-4 * original.max()
    assert float(ours.mean() / x.mean()) == pytest.approx(16, rel=0.1)


def test_legacy_radial_input_equals_the_mrunder_formula():
    """pynufft is not installed, so this is MRUnder's recipe with exact Fourier sums instead of its NUFFT: pad to 2N, forward,
    multiply by the DCF, adjoint, crop, magnitude. Compared up to scale, as the inputs were normalised. The DCF is that of
    the IXI files in Cargo/masks; MRUnder's present code (and MRA-RadialGA30sp) has it one sample off the centre of the spoke."""
    n, spokes = 32, 20
    x = phantoms(n, n, n=1)
    config = {"type": "golden-angle", "spokes": spokes}
    om = make_pattern(config, (n, n), 0)["om"].double()
    dcf = math.pi / spokes * (n - (torch.arange(2 * n, dtype=torch.float64) + 0.5)).abs()
    stored = fixture("Radial30spGA")["dcf"][:512]
    assert np.allclose(stored, math.pi / 30 * np.abs(256 - (np.arange(512) + 0.5)))
    padded = torch.zeros(2 * n, 2 * n, dtype=torch.cdouble)
    padded[n // 2:n + n // 2, n // 2:n + n // 2] = x[0, 0]
    position = torch.arange(2 * n, dtype=torch.float64)
    rows, columns = (torch.exp(-1j * axis[:, None] * position) for axis in om)
    y = torch.einsum("sh,hw,sw->s", rows, padded, columns) * dcf.repeat(spokes)
    image = torch.einsum("sh,s,sw->hw", rows.conj(), y, columns.conj()).abs()[n // 2:n + n // 2, n // 2:n + n // 2]
    ours = Simulator({"type": "nufft", "img_size": (n, n), "legacy_dcf": True}, config, legacy=True)(x, [0])["x0"].abs()[0, 0].double()
    assert error(ours / ours.max(), image / image.max()) < 1e-3


# ---- checks ----

GOOD = {"cartesian": ({"type": "cartesian", "img_size": (64, 64)}, {"type": "varden1d", "fraction": 0.4}, 1.0),
        "ct": ({"type": "ct-fan", "img_size": (64, 64), "n_angles": 90, "n_detectors": 135, "source_distance": 100.0,
                "detector_distance": 37.5}, {"type": "sparse-view", "n_angles": 90, "arc": 360, "every": 3}, 0.02),
        "sr": ({"type": "sr-image", "img_size": (64, 64), "factor": 2}, None, 1.0)}


def simulated(name):
    physics, pattern, scale = GOOD[name]
    simulator = Simulator(physics, pattern, {"type": "gaussian", "snr_db": 30})
    return simulator, simulator(phantoms(64, 64) * scale, [1, 2])


@pytest.mark.parametrize("name", GOOD)
def test_checks_pass_and_measure(name):
    found = run_checks(*simulated(name))
    assert found["adjoint_error"] < 1e-4 and found["noise_level"] > 0
    assert 0.9 < found["x0_scale"] < 1.1
    assert (found["model_mismatch"] > 1e-4) == (name != "cartesian")


def _scaled(method, factor):
    def break_(simulator, out, monkeypatch):
        original = getattr(simulator.physics, method)
        monkeypatch.setattr(simulator.physics, method, lambda *a: factor * original(*a))

    return break_


def _shift(simulator, out, monkeypatch):
    simulator.noise = None
    measure = simulator.measure
    monkeypatch.setattr(simulator, "measure", lambda x: measure(torch.roll(x, 1, -1)))


def _mask(simulator, out, monkeypatch):
    simulator.pattern = {**simulator.pattern, "fraction": 0.7}


def _views(simulator, out, monkeypatch):
    simulator.pattern = {**simulator.pattern, "every": 5}


def _nan(simulator, out, monkeypatch):
    out["y"][0, 0, 3, 3] = math.nan


def _quiet(simulator, out, monkeypatch):
    simulator.noise = {"type": "gaussian", "snr_db": 20}


@pytest.mark.parametrize("name,defect,message", [
    ("cartesian", _scaled("A_adjoint", 1.02), "adjoint"), ("ct", _scaled("A_adjoint", 1.02), "adjoint"),
    ("ct", _scaled("init", 2.0), "scale of x0"), ("cartesian", _scaled("init", 0.5), "scale of x0"),
    ("ct", _shift, "mismatch"), ("sr", _shift, "mismatch"), ("cartesian", _mask, "sampled part"), ("ct", _views, "sampled part"),
    ("cartesian", _nan, "not finite"), ("cartesian", _quiet, "noise")])
def test_checks_find_defects(name, defect, message, monkeypatch):
    simulator, out = simulated(name)
    defect(simulator, out, monkeypatch)
    with pytest.raises(CheckFailed, match=message):
        run_checks(simulator, out)


# ---- command ----

@pytest.fixture
def patternenhancer(monkeypatch, tmp_path):
    """Runs `patternenhancer simulate` on two small NIfTI volumes, (H, W, D) = (32, 40, 10), intensities up to 700."""
    import nibabel as nib

    from patternenhancer.Bridge import cli

    monkeypatch.setattr(cli, "MODULES", ("Engineering.simulate.command",))
    (tmp_path / "in" / "site").mkdir(parents=True)
    for i, path in enumerate(("a.nii.gz", "site/b.nii")):
        data = Phantom((10, 32, 40), seed=i)[0]["x"][0].permute(1, 2, 0).numpy() * 700
        data[..., 0] = 0  # an empty slice
        nib.save(nib.Nifti1Image(data, np.diag([2.0, 2.0, 3.0, 1.0])), tmp_path / "in" / path)

    def run(setting, output="out", *options, **model):
        config = {"recipe": {"setting": setting}, "model": {"arch": "reconresnet", **model}}
        (tmp_path / "recipe.yaml").write_text(yaml.safe_dump(config))
        cli.main(["simulate", "--config", str(tmp_path / "recipe.yaml"), "--input", str(tmp_path / "in"), "--output",
                  str(tmp_path / output), "--device", "cpu", *options])
        return tmp_path / output, json.loads((tmp_path / output / "manifest.json").read_text())

    return run


MRI = {"physics": {"type": "cartesian"}, "pattern": {"type": "random", "accel": 4}, "noise": {"type": "gaussian", "snr_db": 30}}


def test_shifted_legacy_ramp_warns_instead_of_failing_the_scale_check():
    """The published radial-30 weight (DS6) is trained on x0 that is 1.4 to 1.7 times too bright: its own setting was refused."""
    x = phantoms(64, 64)
    simulator = Simulator({"type": "nufft", "img_size": (64, 64), "legacy_dcf": "shifted"}, {"type": "golden-angle", "spokes": 16},
                          legacy=True)
    out = simulator(x, [0, 1])
    with pytest.warns(UserWarning, match="over-weights"):
        assert run_checks(simulator, out)["x0_scale"] > 1.25


def test_command_motion(patternenhancer):
    """A recipe with `pattern: {type: motion}` and no physics writes corrupted images x0 next to the clean x, and no y."""
    from patternenhancer.Engineering.datasets.io.h5 import read_sample

    motion = {"pattern": {"type": "motion", "segments": 4, "degrees": 3.0, "translation": 3.0}}
    out, manifest = patternenhancer({"modality": "mri", "dim": "2d"}, physics=None, **motion)
    sample = read_sample(out / "a.h5")
    assert "y" not in sample and sample["x"].shape == sample["x0"].shape == (10, 1, 32, 40) and not sample["x0"].is_complex()
    assert (sample["x0"] - sample["x"]).abs().mean() > 1e-3 and len(set(manifest["samples"][0]["seeds"])) == 10
    again, _ = patternenhancer({"modality": "mri", "dim": "2d"}, "again", physics=None, **motion)
    assert torch.equal(read_sample(again / "a.h5")["x0"], sample["x0"])


def test_command_2d(patternenhancer, tmp_path):
    import hashlib

    from patternenhancer.Engineering.datasets.io.h5 import read_sample

    out, manifest = patternenhancer({"modality": "mri", "dim": "2d"}, **MRI)
    assert sorted(p.name for p in out.iterdir()) == ["a.h5", "b.h5", "manifest.json"]
    first, second = manifest["samples"]
    assert first["input"] == "a.nii.gz" and second["input"] == "site/b.nii"
    assert first["input_sha256"] == hashlib.sha256((tmp_path / "in" / "a.nii.gz").read_bytes()).hexdigest()
    assert first["checks"]["sampled"] == [0.25, 0.25] and first["checks"]["adjoint_error"][1] < 1e-4
    assert manifest["packages"]["torch"] and manifest["seed"] == 1701 and len(set(first["seeds"] + second["seeds"])) == 20

    sample = read_sample(out / "a.h5")
    assert sample["x"].shape == sample["y"].shape == sample["x0"].shape == (10, 1, 32, 40) and sample["x"].max() == 1
    mask = sample["params"]["mask"]
    assert mask.dtype == torch.bool and (sample["y"][~mask] == 0).all() and not torch.equal(mask[1], mask[2])
    assert sample["spacing"] == (3.0, 2.0, 2.0) and sample["meta"]["slices_first"] and sample["meta"]["x_max"] > 1
    physics = build_physics({"type": "cartesian", "img_size": (32, 40)})
    assert torch.allclose(physics.init(sample["y"]), sample["x0"], atol=1e-5)

    again, _ = patternenhancer({"modality": "mri", "dim": "2d"}, "again", **MRI)
    other, _ = patternenhancer({"modality": "mri", "dim": "2d"}, "other", "--seed", "2", "--count", "2", **MRI)
    assert torch.equal(read_sample(again / "b.h5")["y"], read_sample(out / "b.h5")["y"])
    assert not torch.equal(read_sample(other / "a_sim0.h5")["y"], sample["y"])
    assert not torch.equal(read_sample(other / "a_sim0.h5")["y"], read_sample(other / "a_sim1.h5")["y"])
    with pytest.raises(SystemExit, match="already holds"):
        patternenhancer({"modality": "mri", "dim": "2d"}, **MRI)


def test_command_3d_and_ct(patternenhancer):
    from patternenhancer.Engineering.datasets.io.h5 import read_sample

    out, _ = patternenhancer({"modality": "mri", "dim": "3d"}, **MRI | {"physics": {"type": "cartesian3d"}}, phase={})
    sample = read_sample(out / "a.h5")
    assert sample["x"].shape == sample["y"].shape == (1, 10, 32, 40) and sample["x"].is_complex()
    assert sample["meta"]["synthetic_phase"] and not sample["meta"]["slices_first"]

    ct = {"type": "ct-parallel", "n_angles": 60, "n_detectors": 60, "pixel_spacing": 2.0, "detector_spacing": 2.0}
    out, manifest = patternenhancer({"modality": "ct", "dim": "2d"}, "ct", physics=ct, noise={"type": "ct", "I0": 1e6})
    sample = read_sample(out / "a.h5")
    assert sample["y"].shape == (10, 1, 60, 60) and sample["meta"]["units"] == "1/mm"
    assert sample["x"].min() == pytest.approx(0.02) and 0.02 < sample["x"].max() <= 0.02 * 1.7 + 1e-6  # 0 to 700 HU
    assert manifest["samples"][0]["fine"] == 2.0


def test_command_stops_without_writing(patternenhancer, tmp_path, monkeypatch):
    from patternenhancer.Engineering.physics.cartesian import Cartesian

    with pytest.raises(SystemExit, match="the recipe's operator is for"):
        patternenhancer({"modality": "mri", "dim": "2d"}, **MRI | {"physics": {"type": "cartesian", "img_size": [64, 64]}})
    with pytest.raises(SystemExit, match="modality None"):
        patternenhancer({"dim": "2d"}, **MRI)
    monkeypatch.setattr(Cartesian, "init", lambda self, y: 3 * self.backproject(y))
    with pytest.raises(SystemExit, match="scale of x0"):
        patternenhancer({"modality": "mri", "dim": "2d"}, **MRI)
    assert not list((tmp_path / "out").iterdir())


def test_command_dynamic(patternenhancer, tmp_path):
    import nibabel as nib

    from patternenhancer.Engineering.datasets.io.h5 import read_sample

    for path in (tmp_path / "in").rglob("*.nii*"):
        path.unlink()
    frames = np.stack([Phantom((6, 32, 40), seed=t)[0]["x"][0].permute(1, 2, 0).numpy() for t in range(4)], -1)
    nib.save(nib.Nifti1Image(frames, np.eye(4)), tmp_path / "in" / "dyn.nii.gz")  # (H, W, D, T)
    pattern = {"pattern": {"type": "dynamic", "frame": {"type": "random", "accel": 4}}}
    for dim, kind, shape in (("2d+t", "cartesian", (6, 1, 4, 32, 40)), ("3d+t", "cartesian3d", (1, 4, 6, 32, 40))):
        out, _ = patternenhancer({"modality": "mri", "dim": dim}, dim, **MRI | pattern | {"physics": {"type": kind}})
        sample = read_sample(out / "dyn.h5")
        assert sample["x"].shape == sample["y"].shape == shape
        x = sample["x"][:, 0] if dim == "2d+t" else sample["x"][0].transpose(0, 1)  # (D, T, H, W)
        assert torch.allclose(x[2, 3], torch.from_numpy(frames[:, :, 2, 3]) / float(frames.max()))
        time = sample["params"]["mask"].movedim(2 if dim == "2d+t" else 1, 0)
        assert not torch.equal(time[0], time[1])


def test_one_of_changes_the_operator_from_batch_to_batch():
    sizes, config = set(), [{"type": "sr-image", "img_size": (16, 16), "factor": f} for f in (2, 4)]
    simulator = Simulator({"type": "one-of", "operators": config}, {"type": "which", "n": 2})
    for seed in range(12):
        batch = simulator(torch.rand(2, 1, 16, 16), [seed, seed + 100])
        assert batch["x0"].shape == batch["x"].shape
        sizes.add(tuple(batch["y"].shape[2:]))
    assert sizes == {(8, 8), (4, 4)}


def test_choice_draws_every_pattern():
    from patternenhancer.Engineering.simulate.patterns import make_pattern

    config = {"type": "choice", "patterns": [{"type": "fixture", "name": "1DVarden30"}, {"type": "fixture", "name": "1DVarden10"}]}
    fractions = {round(float(make_pattern(config, (256, 256), s)["mask"].mean()), 2) for s in range(12)}
    assert fractions == {0.27, 0.1}


def test_command_with_one_of(patternenhancer):
    operators = [{"type": "sr-image", "img_size": (10, 32, 40), "factor": f} for f in (2, 2.5)]
    _, manifest = patternenhancer({"modality": "mri", "dim": "3d"}, physics={"type": "one-of", "operators": operators},
                            pattern={"type": "which", "n": 2}, noise={"type": "gaussian", "snr_db": 30})
    assert all(s["checks"]["adjoint_error"][1] < 1e-4 for s in manifest["samples"])


def test_a_truncated_detector_passes_the_checks_but_not_a_wrong_scale(monkeypatch):
    physics = {"type": "ct-fan", "geometry": "pd-unet-fan", "n_angles": 60, "n_detectors": 300}
    x = phantoms(256, 256)[:1] * 0.04
    simulator = Simulator(physics, noise={"type": "ct", "I0": 1e5})
    out = simulator(x, [0])
    assert 1.25 < run_checks(simulator, out)["x0_scale"] < 1.6  # the bright rim
    _scaled("init", 2.0)(simulator, out, monkeypatch)
    with pytest.raises(CheckFailed, match="scale of x0"):
        run_checks(simulator, out)


@pytest.mark.parametrize("coils", [3, 4])
def test_dynamic_multicoil_is_refused(coils):
    """Either the time axis is Fourier transformed, or (as many frames as coils) each coil sees one frame."""
    pattern = {"type": "dynamic", "frame": {"type": "random", "accel": 3}}
    for size in ((4, 32, 32), (32, 32)):
        simulator = Simulator({"type": "multicoil", "img_size": size}, pattern, coils={"coils": coils})
        with pytest.raises(ValueError, match="time axis|multicoil takes"):
            simulator(torch.rand(1, 1, 4, 32, 32), [0])
    single = Simulator({"type": "cartesian", "img_size": (32, 32)}, pattern)(torch.rand(1, 1, 4, 32, 32), [0])
    assert single["y"].shape == (1, 1, 4, 32, 32)
