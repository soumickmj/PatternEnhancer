"""Files on disk through the datasets and the commands. Each test is for a defect that phantoms in memory did not show."""
import json
import os
import subprocess
import sys
import warnings

import h5py
import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch.utils.data import DataLoader, default_collate

from patternenhancer.Bridge import Registry, cli
from patternenhancer.Bridge.AuxiliaryEngines.Inference import (
    reconstruct_measurements,
    reconstruct_patches,
    reconstruct_slices,
)
from patternenhancer.Bridge.AuxiliaryEngines.ReconEngine import ReconEngine
from patternenhancer.Bridge.Registry import Setting, WeightCard, cards, load_engine, save_weight
from patternenhancer.Bridge.Registry.weights import find_card
from patternenhancer.Engineering.datasets import build_dataset, io
from patternenhancer.Engineering.datasets.fastmri import coil_maps
from patternenhancer.Engineering.datasets.io.h5 import read_sample
from patternenhancer.Engineering.datasets.phantom import Phantom
from patternenhancer.Engineering.physics.fft import fftc
from patternenhancer.Engineering.physics.multicoil import simulate_coil_maps

TINY = {"res_blocks": 1, "starting_nfeatures": 4, "res_drop_prob": 0.0}
UNET = {"wf": 2, "depth": 2, "padding": True}
SIZE = [32, 32]
CARTESIAN = {"type": "cartesian", "img_size": SIZE}
SETTING = {"modality": "mri", "task": "recon", "dim": "2d", "sampling": "cartesian", "domain": "image", "dtype": "real"}
LINES = torch.zeros(32)
LINES[::3] = LINES[10:22] = 1


@pytest.fixture(autouse=True)
def site(tmp_path, monkeypatch):
    """No test sees or writes the real weights, cache and lock file."""
    for name in ("PATTERNENHANCER_WEIGHTS", "PATTERNENHANCER_WEIGHTS_PATH", "PATTERNENHANCER_CACHE"):
        monkeypatch.setenv(name, str(tmp_path / "site" / name.lower()))
    monkeypatch.setattr(cards, "LOCK_FILE", tmp_path / "weights.lock.json")
    monkeypatch.setattr(Registry.weights, "LOCK_FILE", tmp_path / "weights.lock.json")


def phantom(size, seed=0):
    return Phantom(size, 1, seed=seed)[0]["x"][0]


def nifti(path, volume):
    """`volume` is (D, H, W), or (D, H, W, T)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.moveaxis(np.asarray(volume), 0, 2), np.eye(4)), path)
    return path


def weight(folder, setting=SETTING, **config):
    config = {"arch": "reconresnet", "arch_args": TINY, **config}
    engine = ReconEngine(**config)
    return save_weight(folder, engine.net.state_dict(), config, WeightCard(f"{config['arch']}/{folder.name}", config["arch"], Setting(**setting)))


def recipe(tmp_path, name="tiny", data=None, setting=None, trainer=None, **model):
    config = {"recipe": {"status": "experimental", "setting": {**SETTING, **(setting or {})}},
              "model": {"arch": "reconresnet", "arch_args": TINY, "physics": CARTESIAN, "pattern": {"type": "equispaced", "accel": 2}, **model},
              "data": data or {"train": {"type": "phantom", "size": SIZE, "length": 2}},
              "trainer": {"max_epochs": 1, "accelerator": "cpu", "devices": 1, "logger": False, "enable_progress_bar": False,
                          "enable_model_summary": False, "log_every_n_steps": 1, **(trainer or {})}}
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def run(*args):
    cli.main([str(a) for a in args])


@pytest.fixture
def infer(monkeypatch):
    """infer(...) runs the command with a network that returns its input; `infer.seen` are the inputs."""
    original, seen = Registry.load_engine, []

    def echo(weight, near=None):
        engine, card = original(weight, near)
        engine.net.forward = lambda x, **_: seen.append(x) or x
        return engine, card

    def command(*args):
        monkeypatch.setattr(Registry, "load_engine", echo)
        run("infer", "--device", "cpu", *args)

    command.seen = seen
    return command


def fastmri_file(path, coils=1, mask=None, depth=2, target=True, size=32, readout=48):
    """A file in the fastMRI layout with twice the readout (H) of a `size` x `size` image. Returns the image."""
    x = torch.stack([phantom([size, size], s) for s in range(depth)])
    full = torch.zeros(depth, readout, size)
    full[:, (readout - size) // 2:(readout + size) // 2] = x
    maps = simulate_coil_maps([readout, size], coils, seed=1) if coils > 1 else torch.ones(1, readout, size, dtype=torch.cfloat)
    y = fftc(maps[None] * full[:, None]) * 1e-4  # fastMRI intensities are this small
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f["kspace"] = (y if mask is None else y * mask).numpy()[:, slice(None) if coils > 1 else 0]
        if mask is not None:
            f["mask"] = mask.numpy()
        if target:
            f["reconstruction_rss" if coils > 1 else "reconstruction_esc"] = (x * 1e-4).numpy()
            f.attrs["max"] = float(x.max() * 1e-4)
    return x * 1e-4


def nrmse(a, b):
    return float((a - b).norm() / b.norm())


# ---- normalisation and measurements ------------------------------------------------------------------------------------

def test_legacy_norm_does_not_divide_a_scaled_volume_again(tmp_path):
    strong = phantom(SIZE)
    volume = torch.stack([strong, 0.05 * strong]) * 1500
    nifti(tmp_path / "gt" / "a.nii.gz", volume)
    nifti(tmp_path / "lr" / "a.nii.gz", volume * 0.2)
    engine = ReconEngine("reconresnet", TINY, norm="legacy", physics=CARTESIAN, pattern={"type": "equispaced", "accel": 2}, legacy=True)
    batch = next(iter(DataLoader(build_dataset({"type": "slices", "root": str(tmp_path / "gt")}), batch_size=2)))
    _, _, seen, _ = engine(batch)
    assert torch.allclose(seen["x"].amax((1, 2, 3)), torch.tensor([1.0, 0.05]))
    peaks = seen["x0"].abs().amax((1, 2, 3))
    assert peaks[0] == pytest.approx(1, abs=0.01) and peaks[1] == pytest.approx(0.05, abs=0.001)  # the weak slice stays weak
    pairs = build_dataset({"type": "pairs", "input": str(tmp_path / "lr"), "gt": str(tmp_path / "gt")})
    _, _, seen, _ = ReconEngine("reconresnet", TINY, norm="legacy")(default_collate([pairs[0], pairs[1]]))
    assert all(torch.allclose(seen[k].amax((1, 2, 3)), torch.tensor([1.0, 0.05])) for k in ("x", "x0"))


@pytest.mark.parametrize("norm", ["input", "legacy"])
@pytest.mark.parametrize("dc", [None, "hard", "soft"])
def test_magnitude_network_on_an_object_with_phase(norm, dc):
    """A perfect network gives |x|; scale and data consistency must not spoil it because k-space has a phase."""
    x = torch.stack([phantom(SIZE, s) for s in range(2)])[:, None]
    ramp = torch.linspace(-2, 2, 32)
    engine = ReconEngine("reconresnet", TINY, norm=norm, dc=dc, physics=CARTESIAN).eval()
    mask = LINES.expand(2, 1, 32, 32)
    engine.physics.update(mask=mask)
    y = engine.physics.A(torch.polar(x, (ramp + ramp[:, None] ** 2).expand_as(x)))
    peak = engine.physics.init(y).abs().amax((1, 2, 3), keepdim=True) if norm == "input" else x.amax((1, 2, 3), keepdim=True)
    engine.net.forward = lambda _: x / peak
    with torch.no_grad():
        out = engine.reconstruct({"y": y, "params": {"mask": mask}})
    assert nrmse(out.abs(), x) < 0.05


def test_kspace_without_a_mask_uses_its_own_samples(tmp_path):
    """Not the full mask of the operator (hard data consistency would discard the network), nor that of the file before."""
    other = LINES.roll(1)
    fastmri_file(tmp_path / "a.h5", mask=LINES, target=False, readout=32)
    x = fastmri_file(tmp_path / "b.h5", mask=other, target=False, readout=32)
    with h5py.File(tmp_path / "b.h5", "a") as f:
        del f["mask"]
    weight(tmp_path / "w", physics=CARTESIAN)
    for name, files in (("alone", ["b.h5"]), ("after", ["a.h5", "b.h5"])):
        run("infer", "--device", "cpu", "--weight", tmp_path / "w", "--dc", "hard", "--input", *(tmp_path / f for f in files), "--output", tmp_path / name)
    alone, after = (io.read(tmp_path / n / "b.nii.gz").data for n in ("alone", "after"))
    assert torch.equal(alone, after)
    zero_filled = ReconEngine("reconresnet", TINY, physics=CARTESIAN).physics.init(fftc(x.to(torch.cfloat)) * other).abs()
    assert nrmse(alone, zero_filled) > 0.01  # the estimate of the network is in the lines nobody measured


def test_bool_masks_of_simulated_files_train_ssdu(tmp_path):
    nifti(tmp_path / "v" / "a.nii.gz", torch.stack([phantom(SIZE, s) for s in range(2)]) * 100)
    config = recipe(tmp_path, arch_args={**TINY, "in_channels": 2, "out_channels": 2}, representation="channels",
                    data={"train": {"type": "measurements", "root": str(tmp_path / "sim")}, "batch_size": 2})
    run("simulate", "--config", config, "--input", tmp_path / "v", "--output", tmp_path / "sim", "--device", "cpu")
    assert read_sample(tmp_path / "sim" / "a.h5")["params"]["mask"].dtype == torch.bool
    weight(tmp_path / "parent", arch_args={**TINY, "in_channels": 2, "out_channels": 2}, representation="channels", physics=CARTESIAN)
    run("finetune", "--weight", tmp_path / "parent", "--config", config, "--method", "self-supervised", "--output", tmp_path / "child")
    engine, card = load_engine(tmp_path / "child")
    assert card.method == "self-supervised" and type(engine.self_supervised).__name__ == "SSDU"


def test_self_supervised_method_fits_the_operator():
    from patternenhancer.Engineering.losses.self_supervised import build_self_supervised
    from patternenhancer.Engineering.physics import build_physics

    ct = build_physics({"type": "ct-parallel", "img_size": SIZE, "n_angles": 12, "arc": 180, "n_detectors": 48, "detector_spacing": 1.0,
                        "pixel_spacing": 1.0})
    assert type(build_self_supervised({"type": "auto", "splits": 3}, ct)).__name__ == "Noise2Inverse"
    with pytest.raises(ValueError, match="neither"):
        build_self_supervised({"type": "auto"}, build_physics({"type": "nufft", "img_size": [16, 16]}))


# ---- fastMRI -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("coils", [1, 4])
def test_fastmri_training_undersamples_the_cropped_image(tmp_path, coils):
    truth = fastmri_file(tmp_path / "f" / "a.h5", coils)
    data = build_dataset({"type": "fastmri", "root": str(tmp_path / "f")})
    item = data[1]
    assert "y" not in item and item["x"].shape == (1, 32, 32) and item["x"].is_complex()
    assert nrmse(item["x"].abs()[0], truth[1] / truth.max()) < 0.1
    physics = {"type": "multicoil", "img_size": SIZE} if coils > 1 else CARTESIAN
    engine = ReconEngine("reconresnet", TINY, physics=physics, pattern={"type": "equispaced", "accel": 4},
                         coils={"coils": 7} if coils > 1 else None)
    batch = engine.measure(default_collate([data[0], data[1]]))
    assert batch["y"].shape == (2, coils, 32, 32) and 0.1 < float((batch["y"] != 0).float().mean()) < 0.5
    if coils > 1:  # those of the file, not the simulated ones of `coils`
        assert torch.equal(batch["params"]["coil_maps"][1], item["params"]["coil_maps"])
        assert data[1]["params"]["coil_maps"] is item["params"]["coil_maps"]  # estimated once
    assert engine.training_step(default_collate([data[0], data[1]]), 0).isfinite()


def test_fastmri_file_with_a_mask_collates_and_fits_the_operator(tmp_path):
    fastmri_file(tmp_path / "a.h5", 4, LINES, target=False)
    data = build_dataset({"type": "fastmri", "root": str(tmp_path / "a.h5"), "size": 32})
    batch = default_collate([data[0], data[1]])
    assert "x" not in batch and batch["y"].shape == (2, 4, 32, 32) and batch["params"]["mask"].shape == (2, 1, 32, 32)
    assert not batch["y"][..., LINES == 0].any()
    out = ReconEngine("reconresnet", TINY, norm="legacy", physics={"type": "multicoil", "img_size": SIZE}).eval().reconstruct(batch)
    assert out.shape == (2, 1, 32, 32)


@pytest.mark.parametrize("coils", [1, 4])
@pytest.mark.parametrize("norm", ["input", "legacy"])
def test_infer_on_multicoil_fastmri_gives_the_image_of_the_scanner(tmp_path, infer, norm, coils):
    """k-space is larger than the images the weight was trained on."""
    truth = fastmri_file(tmp_path / "a.h5", coils, LINES)
    weight(tmp_path / "w", {**SETTING, "coils": "multi"}, norm=norm, physics={"type": "multicoil", "img_size": SIZE})
    infer("--weight", tmp_path / "w", "--input", tmp_path / "a.h5", "--output", tmp_path / "out")
    out = io.read(tmp_path / "out" / "a.nii.gz").data
    assert out.shape == truth.shape and nrmse(out, truth) < 0.35  # without a network: coil-combined and aliased


def test_coil_maps_use_only_the_sampled_centre():
    x = phantom([48, 48])
    y = fftc(simulate_coil_maps([48, 48], 4, seed=0)[None] * x[None, None])
    full, narrow = coil_maps(y), torch.zeros(48)
    narrow[::4] = narrow[18:30] = 1  # 12 central lines, fewer than ESPIRiT's usual 24
    inside = x > 0.1
    some = coil_maps(y * narrow)
    assert ((full - some).abs().square().sum(1).sqrt()[0][inside]).mean() < 0.15
    with pytest.raises(ValueError, match="fully sampled centre"):
        coil_maps(y * torch.arange(48).remainder(2))


def test_3d_multicoil_kspace_gets_maps():
    x, maps = phantom([16, 24, 24]), simulate_coil_maps([16, 24, 24], 3, seed=0)
    engine = ReconEngine("reconresnet", TINY, norm="none", physics={"type": "multicoil", "img_size": [16, 24, 24]}).eval()
    engine.net.forward = lambda x0: x0
    out = reconstruct_measurements(engine, io.Volume(x, extra={"y": fftc(maps * x, (-3, -2, -1))}))
    inside = x > 0.1
    assert out.shape == x.shape and ((out - x)[inside].abs() / x[inside]).mean() < 0.1


# ---- infer ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dim", ["2d", "3d"])
def test_infer_gives_the_network_the_initial_image_of_a_sample_not_its_truth(tmp_path, infer, dim):
    size = SIZE if dim == "2d" else [8, 16, 16]
    nifti(tmp_path / "v.nii.gz", (torch.stack([phantom(SIZE, s) for s in range(3)]) if dim == "2d" else phantom(size)) * 700)
    physics = {"type": "cartesian" if dim == "2d" else "cartesian3d", "img_size": size}
    config = recipe(tmp_path, setting={"dim": dim}, physics=physics)
    run("simulate", "--config", config, "--input", tmp_path / "v.nii.gz", "--output", tmp_path / "sim", "--device", "cpu")
    net = {} if dim == "2d" else {"arch": "unet3d", "arch_args": UNET}
    weight(tmp_path / "w", {**SETTING, "dim": dim}, norm="none", **net)
    infer("--weight", tmp_path / "w", "--input", tmp_path / "sim" / "v.h5", "--output", tmp_path / "out")
    sample, out = read_sample(tmp_path / "sim" / "v.h5"), io.read(tmp_path / "out" / "v.nii.gz").data
    assert torch.allclose(out, sample["x0"].squeeze().abs() * sample["meta"]["x_max"], rtol=1e-4, atol=1e-2)
    assert nrmse(out, sample["x"].squeeze() * sample["meta"]["x_max"]) > 0.05


def test_3d_patches_keep_negative_hu_and_complex_values(tmp_path, infer):
    hu = phantom([10, 16, 16]) * 2000 - 1000
    nifti(tmp_path / "ct.nii.gz", hu)
    weight(tmp_path / "w", {"modality": "ct", "task": "denoise", "dim": "3d"}, arch="unet3d", arch_args=UNET, norm="window", window=[-1024, 3071])
    infer("--weight", tmp_path / "w", "--input", tmp_path / "ct.nii.gz", "--output", tmp_path / "out", "--patch", 8, 8, 8)
    assert torch.allclose(io.read(tmp_path / "out" / "ct.nii.gz").data, hu, atol=1e-2)
    z = torch.polar(phantom([8, 16, 16]), phantom([8, 16, 16], 3))
    engine = ReconEngine("unet3d", UNET, representation="complex").eval()
    engine.net.forward = lambda x: x
    assert torch.allclose(reconstruct_patches(engine, z, (4, 8, 8)), z, atol=1e-5)


def test_ct_projections_give_hu_and_a_spread_without_offset(tmp_path, infer):
    ct = {"type": "ct-parallel", "img_size": SIZE, "n_angles": 24, "arc": 180, "n_detectors": 48, "detector_spacing": 1.0, "pixel_spacing": 1.0}
    nifti(tmp_path / "ct.nii.gz", torch.stack([phantom(SIZE, s) for s in range(2)]) * 1500 - 1000)
    setting = {"modality": "ct", "task": "recon", "dim": "2d", "sampling": "parallel"}
    config = recipe(tmp_path, setting=setting, physics=ct, pattern={"type": "full", "n_angles": 24, "arc": 180}, fine=1)
    run("simulate", "--config", config, "--input", tmp_path / "ct.nii.gz", "--output", tmp_path / "sim", "--device", "cpu")
    weight(tmp_path / "w", setting, physics=ct, norm="none")
    infer("--weight", tmp_path / "w", "--input", tmp_path / "sim" / "ct.h5", "--output", tmp_path / "out", "--uncertainty", "weight-noise",
          "--samples", 2)
    image, spread = (io.read(tmp_path / "out" / f"ct{end}.nii.gz").data for end in ("", "_std"))
    assert image.min() < -900 and image.max() > -500
    assert spread.abs().max() < 1e-3  # the network ignores its weights here: not -1000 HU


def test_odd_sizes_keep_their_grid():
    """ReconResNet rounds a size up to a multiple of 4: the surplus is at the end of each axis."""
    flat, deep = ReconEngine("reconresnet", TINY).eval(), ReconEngine("reconresnet", {**TINY, "is3D": True}).eval()
    x = torch.rand(2, 33, 45)
    out = reconstruct_slices(flat, x)
    with torch.inference_mode():
        whole = flat.net(x[:1, None] / x[:1].max())[0, 0] * x[:1].max()
    assert whole.shape == (36, 48) and out.shape == x.shape and torch.allclose(out[0], whole[:33, :45], atol=1e-5)
    assert reconstruct_patches(deep, torch.rand(9, 17, 18), (9, 17, 18)).shape == (9, 17, 18)


def test_infer_refuses_before_it_computes(tmp_path, infer):
    for folder in ("s1", "s2"):
        nifti(tmp_path / folder / "T1.nii.gz", phantom([4, *SIZE]))
    nifti(tmp_path / "s1" / "T2.nii.gz", phantom([4, *SIZE]))
    weight(tmp_path / "w")
    same = [tmp_path / "s1" / "T1.nii.gz", tmp_path / "s2" / "T1.nii.gz"]
    with pytest.raises(SystemExit, match="would both be written"):
        infer("--weight", tmp_path / "w", "--input", *same, "--output", tmp_path / "out")
    nifti(tmp_path / "out" / "T1.nii.gz", phantom([4, *SIZE]))
    with pytest.raises(SystemExit, match="exists"):
        infer("--weight", tmp_path / "w", "--input", tmp_path / "s1" / "T2.nii.gz", same[0], "--output", tmp_path / "out")
    with pytest.raises(SystemExit, match="--dc needs raw data"):
        infer("--weight", tmp_path / "w", "--dc", "hard", "--input", same[0], "--output", tmp_path / "new")
    assert not infer.seen
    # a weight whose own recipe has data consistency also runs on images, and says that there was none
    weight(tmp_path / "dc", physics=CARTESIAN, dc="hard")
    infer("--weight", tmp_path / "dc", "--input", same[0], "--output", tmp_path / "new", "--uncertainty", "tta", "--samples", "8")
    record = json.loads((tmp_path / "new" / "T1.nii.gz.json").read_text())
    assert record["data_consistency"] is None and record["uncertainty"]["samples"] == 4, "half turns and flips only"
    assert (tmp_path / "new" / "T1_std.nii.gz").exists()


def test_infer_refuses_a_prior_that_it_would_not_use(tmp_path, infer):
    fastmri_file(tmp_path / "a.h5", 1, LINES)
    nifti(tmp_path / "prior.nii.gz", phantom([2, *SIZE]))
    weight(tmp_path / "w", physics=CARTESIAN)
    with pytest.raises(SystemExit, match="--prior has no place"):
        infer("--weight", tmp_path / "w", "--input", tmp_path / "a.h5", "--prior", tmp_path / "prior.nii.gz", "--output", tmp_path / "out")


def test_infer_explains_simulated_dynamic_samples(tmp_path, infer):
    series = torch.stack([phantom([8, 16, 16], t) for t in range(3)], -1)
    nifti(tmp_path / "d.nii.gz", series)
    config = recipe(tmp_path, setting={"task": "sr", "dim": "3d+t", "sampling": "image"}, pattern=None,
                    physics={"type": "sr-kspace", "img_size": [8, 16, 16], "factor": 2, "axes": [-2, -1]})
    run("simulate", "--config", config, "--input", tmp_path / "d.nii.gz", "--output", tmp_path / "sim", "--device", "cpu")
    weight(tmp_path / "w", {**SETTING, "task": "sr", "dim": "3d+t", "sampling": "image"}, arch="ddos-unet", arch_args=UNET)
    with pytest.raises(SystemExit, match="4D NIfTI"):
        infer("--weight", tmp_path / "w", "--input", tmp_path / "sim" / "d.h5", "--output", tmp_path / "out")


# ---- datasets ------------------------------------------------------------------------------------------------------------

def test_a_name_in_a_split_is_not_the_beginning_of_another_number(tmp_path):
    for i in (1, 10, 12, 21):
        nifti(tmp_path / "v" / f"sub-{i}_T1.nii.gz", phantom(SIZE)[None])
    pd.DataFrame({"train": ["sub-1"], "val": ["sub-10_T1"]}).to_csv(tmp_path / "s.csv", index=False)
    files = {s: [f.name for f in build_dataset({"type": "slices", "root": str(tmp_path / "v"), "split_csv": str(tmp_path / "s.csv"),
                                                "split": s}).files] for s in ("train", "val")}
    assert files == {"train": ["sub-1_T1.nii.gz"], "val": ["sub-10_T1.nii.gz"]}


def test_second_contrast_goes_from_the_files_through_the_network(tmp_path, monkeypatch):
    for folder, factor in (("t1", 900), ("t2", 70)):
        nifti(tmp_path / folder / "a.nii.gz", torch.stack([phantom(SIZE, s + (factor == 70)) for s in range(4)]) * factor)
    t2 = io.read(tmp_path / "t2" / "a.nii.gz").data
    for kind in ({"type": "slices"}, {"type": "patches", "patch_size": [4, 32, 32], "per_volume": 1}):
        item = build_dataset({**kind, "root": str(tmp_path / "t1"), "prior_root": str(tmp_path / "t2")})[0]
        want = t2[0] if kind["type"] == "slices" else t2
        assert torch.allclose(item["prior"][0], want / t2.max()) and item["meta"]["prior_max"] == pytest.approx(float(t2.max()))
    two = {"arch_args": {**TINY, "in_channels": 2}, "norm": "legacy"}
    engine = ReconEngine("reconresnet", **two, physics=CARTESIAN, pattern={"type": "equispaced", "accel": 2})
    data = build_dataset({"type": "slices", "root": str(tmp_path / "t1"), "prior_root": str(tmp_path / "t2")})
    seen = []
    original = engine.net.forward
    monkeypatch.setattr(engine.net, "forward", lambda x: seen.append(x) or original(x))
    assert engine.training_step(default_collate([data[0], data[1]]), 0).isfinite()
    assert torch.allclose(seen[0][:, 1], t2[:2] / t2.max())  # not divided by the maximum of the other contrast
    weight(tmp_path / "w", **two)
    run("infer", "--device", "cpu", "--weight", tmp_path / "w", "--input", tmp_path / "t1" / "a.nii.gz", "--prior",
        tmp_path / "t2" / "a.nii.gz", "--output", tmp_path / "out")
    assert io.read(tmp_path / "out" / "a.nii.gz").data.shape == t2.shape
    nifti(tmp_path / "t2" / "a.nii.gz", t2[:3])
    with pytest.raises(ValueError, match="3 slices, but a.nii.gz has 4"):
        data = build_dataset({"type": "slices", "root": str(tmp_path / "t1"), "prior_root": str(tmp_path / "t2")})
        data[0]


def test_augmentation_turns_all_images_of_an_item_alike(tmp_path):
    volume = torch.rand(4, 16, 16) + 0.1
    volume /= volume.max()
    for folder in ("gt", "lr", "t2"):
        nifti(tmp_path / folder / "a.nii.gz", volume)
    common = {"type": "pairs", "input": str(tmp_path / "lr"), "gt": str(tmp_path / "gt"), "prior_root": str(tmp_path / "t2")}
    for kind in ({}, {"mode": "patches", "patch_size": [4, 16, 16], "per_volume": 1}):
        plain, data = build_dataset({**common, **kind}), build_dataset({**common, **kind, "augment": True})
        shapes = set()
        for epoch in range(12):
            data.set_epoch(epoch)
            item = data[0]
            assert torch.equal(item["x"], item["x0"]) and torch.equal(item["x"], item["prior"]) and torch.equal(item["x"], data[0]["x"])
            assert torch.equal(item["x"].flatten().sort()[0], plain[0]["x"].flatten().sort()[0])  # the same values elsewhere
            shapes.add(item["x"].numpy().tobytes())
        assert len(shapes) >= 4
    for name in ("measurements", "fastmri"):
        with pytest.raises(ValueError, match="do not turn with the image"):
            build_dataset({"type": name, "root": str(tmp_path), "augment": True})


def test_ct_training_warns_once_about_another_pixel_size(tmp_path):
    ct = {"type": "ct-parallel", "img_size": SIZE, "n_angles": 12, "arc": 180, "n_detectors": 48, "detector_spacing": 1.0, "pixel_spacing": 1.0}
    nib.save(nib.Nifti1Image(np.zeros((32, 32, 2), "f4"), np.diag([0.7, 0.7, 2, 1])), tmp_path / "a.nii.gz")
    batch = default_collate([build_dataset({"type": "slices", "root": str(tmp_path / "a.nii.gz"), "units": "mu"})[0]])
    engine = ReconEngine("reconresnet", TINY, norm="none", physics=ct, pattern={"type": "full", "n_angles": 12, "arc": 180}, fine=1)
    with pytest.warns(UserWarning, match="operator assumes 1.0 mm"):
        engine.measure(batch)
    right = ReconEngine("reconresnet", TINY, norm="none", physics={**ct, "pixel_spacing": 0.7, "detector_spacing": 0.7},
                        pattern={"type": "full", "n_angles": 12, "arc": 180}, fine=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        engine.measure(batch)  # only once
        right.measure(batch)


def test_auxiliary_outputs_are_compared_in_the_units_of_the_network():
    """Norm "input": a network that gives the truth in its own units, also in its auxiliary outputs, has no loss."""
    engine = ReconEngine("unet-mss", {**UNET, "depth": 3}, physics={"type": "sr-kspace", "img_size": [8, 16, 16], "factor": 2})
    x = phantom([8, 16, 16])[None, None] * 0.4
    batch = engine.measure({"x": x, "meta": {"seed": [1]}})
    perfect = x / batch["x0"].abs().max()
    engine.net.forward = lambda _: (perfect, (perfect, perfect))
    assert float(engine._supervised(batch)[0]) < 1e-6


def test_dynamic_patches_move_from_epoch_to_epoch(tmp_path):
    nifti(tmp_path / "a.nii.gz", np.random.default_rng(0).random((8, 24, 24, 3), dtype=np.float32))
    config = {"type": "dynamic", "root": str(tmp_path / "a.nii.gz"), "patch_size": [8, 8, 8]}
    for fixed in (False, True):
        data = build_dataset({**config, "fixed": fixed})
        first = data[0]["x"]
        data.set_epoch(1)
        assert torch.equal(data[0]["x"], first) == fixed


# ---- cards, weights and evaluation ---------------------------------------------------------------------------------------

def test_an_interrupted_run_is_not_continued_for_something_else(tmp_path):
    weight(tmp_path / "a", physics=CARTESIAN)
    weight(tmp_path / "b", physics=CARTESIAN)
    nifti(tmp_path / "v" / "x.nii.gz", phantom([4, *SIZE]))
    config, out = recipe(tmp_path), tmp_path / "child"
    run("finetune", "--weight", tmp_path / "a", "--config", config, "--output", out)
    (out / "model.safetensors").unlink()  # as if killed before the export
    with pytest.raises(ValueError, match="interrupted run of something else"):
        run("finetune", "--weight", tmp_path / "b", "--config", config, "--output", out)
    other_data = '--data.train={"type": "slices", "root": "%s"}' % (tmp_path / "v")
    with pytest.raises(ValueError, match="interrupted run of something else"):
        run("finetune", "--weight", tmp_path / "a", "--config", config, "--output", out, other_data)
    run("finetune", "--weight", tmp_path / "a", "--config", config, "--output", out, "--trainer.max_epochs=2")
    assert WeightCard.read(out).parent.startswith("reconresnet/a@")


@pytest.mark.slow
def test_validation_loss_is_that_of_all_processes(tmp_path):
    for i in range(4):  # two items for each process, of very different intensity
        nifti(tmp_path / "v" / f"v{i}.nii.gz", phantom(SIZE, i)[None] * (1 if i % 2 else 100))
    val = {"type": "slices", "root": str(tmp_path / "v"), "units": "hu"}
    config = recipe(tmp_path, data={"train": {"type": "phantom", "size": SIZE, "length": 4}, "val": val, "batch_size": 1},
                    trainer={"devices": 2, "strategy": "ddp"})
    done = subprocess.run([sys.executable, "-m", "patternenhancer.Bridge.cli", "train", "--config", str(config), "--output", str(tmp_path / "w")],
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, capture_output=True, text=True, timeout=200)
    assert done.returncode == 0, done.stderr[-2000:]
    engine, card = load_engine(tmp_path / "w")
    data = build_dataset(val)
    with torch.no_grad():
        losses = [float(engine._supervised(default_collate([data[i]]))[0]) for i in range(4)]
    assert card.metrics["val_loss"] == pytest.approx(np.mean(losses), rel=1e-3)


def test_validation_metrics_are_reduced_over_the_processes(monkeypatch):
    logged = {}
    engine = ReconEngine("reconresnet", TINY, physics=CARTESIAN)
    monkeypatch.setattr(engine, "log", lambda name, value, **kwargs: logged.update({name: kwargs}))
    engine.validation_step({"x": phantom(SIZE)[None, None], "meta": {"seed": [1]}}, 0)
    assert all(logged[name]["sync_dist"] for name in ("val_loss", "val_ssim"))


def test_one_id_in_two_folders_and_a_foreign_folder(tmp_path, monkeypatch, capsys):
    made = {}
    for seed, root in enumerate(("r1", "r2")):
        torch.manual_seed(seed)
        made[root] = weight(tmp_path / root / "x")
    monkeypatch.setenv("PATTERNENHANCER_WEIGHTS_PATH", os.pathsep.join(str(tmp_path / r) for r in made))
    for card in made.values():
        assert find_card(f"{card.id}@{card.sha256[:12]}").path == card.path
    capsys.readouterr()
    find_card("reconresnet/x")
    assert "different weights called reconresnet/x" in capsys.readouterr().err
    foreign = tmp_path / "r2" / "hub"  # a repository of somebody else
    foreign.mkdir()
    (foreign / "README.md").write_text("---\nlicense: mit\n---\nhello\n")
    (foreign / "model.safetensors").write_bytes(b"")
    assert find_card(f"reconresnet/x@{made['r1'].sha256[:12]}").path == made["r1"].path
    run("weights", "verify")
    with open(tmp_path / "r1" / "x" / "model.safetensors", "ab") as f:
        f.write(b"x")
    with pytest.raises(SystemExit):
        run("weights", "verify")
    assert capsys.readouterr().out.count("WRONG") == 1


def test_recipes_with_a_base_can_be_added_and_simulated(tmp_path):
    base = recipe(tmp_path, "base", norm="window", window=[0, 2])
    child = tmp_path / "child.yaml"
    child.write_text(yaml.safe_dump({"recipe": {"status": "experimental", "base": "base.yaml", "setting": SETTING},
                                     "model": {"arch": "reconresnet", "arch_args": {**TINY, "res_blocks": 2}}}))
    torch.save(ReconEngine("reconresnet", {**TINY, "res_blocks": 2}).net.state_dict(), tmp_path / "c.pth")
    run("weights", "add", tmp_path / "c.pth", "--arch", "reconresnet", "--recipe", child, "--id", "reconresnet/c", "--data", "d",
        "--licence", "mit", "--root", tmp_path / "root")
    config = json.loads((tmp_path / "root" / "reconresnet" / "c" / "config.json").read_text())
    assert config["window"] == [0, 2] and config["physics"] == yaml.safe_load(base.read_text())["model"]["physics"]
    assert config["arch_args"]["res_blocks"] == 2
    nifti(tmp_path / "v.nii.gz", phantom([4, *SIZE]))
    run("simulate", "--config", child, "--input", tmp_path / "v.nii.gz", "--output", tmp_path / "sim", "--device", "cpu")
    assert read_sample(tmp_path / "sim" / "v.h5")["y"].shape == (4, 1, 32, 32)


def test_a_weight_loads_without_the_files_of_its_training_loss(tmp_path):
    from patternenhancer.Bridge.WarpDrives.DDoS.VSeg import UNetVSeg

    torch.save(UNetVSeg(n1=2).state_dict(), tmp_path / "loss.pth")
    loss = {"type": "perceptual", "loss_model": "unet3Dds", "weights": str(tmp_path / "loss.pth"), "n1": 2}
    weight(tmp_path / "w", {**SETTING, "dim": "3d"}, arch="unet3d", arch_args=UNET, loss=loss)
    (tmp_path / "loss.pth").unlink()
    assert load_engine(tmp_path / "w")[0].hparams.loss == loss


def test_push_only_lists_without_the_flag(tmp_path, monkeypatch, capsys):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: pytest.fail("a dry run must not touch the Hub"))
    weight(tmp_path / "w", loss={"type": "ssim"}, pattern={"type": "fixture", "name": "/data/site/mask.npz"}, physics=CARTESIAN)
    run("weights", "push", tmp_path / "w", "--repo", "somebody/some-weight")
    out = capsys.readouterr().out
    assert "Nothing was uploaded" in out and "model.safetensors" in out and "licence MISSING" in out and "/data/site/mask.npz" in out


def test_push_uploads_only_the_weight_files_to_a_private_repo(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []

    class Api:
        def create_repo(self, repo, **k):
            calls.append(("create_repo", repo, k))

        def upload_folder(self, **k):
            calls.append(("upload_folder", k))
            return "https://huggingface.co/somebody/some-weight/commit/abc"

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    folder = tmp_path / "w"
    weight(folder)
    with pytest.raises(SystemExit, match="no licence"):
        run("weights", "push", folder, "--repo", "somebody/some-weight", "--push")
    assert not calls
    card = Registry.resolve(folder)
    card.licence = "mit"
    card.write(folder, (folder / "README.md").read_text().split("---", 2)[2])
    run("weights", "push", folder, "--repo", "somebody/some-weight", "--push")
    assert calls[0] == ("create_repo", "somebody/some-weight", {"private": True, "exist_ok": True})
    upload = calls[1][1]
    assert upload["repo_id"] == "somebody/some-weight" and upload["folder_path"] == str(card.path)
    assert upload["allow_patterns"] == ["config.json", "README.md", "model.safetensors"]


def test_evaluate_uses_one_ssim_and_pairs_by_name(tmp_path):
    rng = np.random.default_rng(0)
    for name, depth in (("a", 8), ("b", 16)):
        truth = phantom([depth, *SIZE], depth).numpy()
        nifti(tmp_path / "gt" / f"{name}.nii.gz", truth)
        nifti(tmp_path / "pred" / f"{name}.nii.gz", truth + rng.normal(0, 0.05, truth.shape).astype("f4"))
    nifti(tmp_path / "pred" / "a_std.nii.gz", truth)  # `infer --uncertainty` writes it there
    run("evaluate", "--pred", tmp_path / "pred", "--gt", tmp_path / "gt", "--output", tmp_path / "both")
    from patternenhancer.Engineering import metrics

    table = pd.read_csv(tmp_path / "both" / "per_subject.csv").set_index("subject")
    pred, gt = (io.read(tmp_path / d / "b.nii.gz").data for d in ("pred", "gt"))
    assert table.ssim["b"] == pytest.approx(metrics.ssim(pred, gt, float(gt.max()), "slice"))
    assert json.loads((tmp_path / "both" / "metrics.json").read_text())["ssim_mode"] == "slice"
    for name in ("a.nii.gz", "a_std.nii.gz"):
        (tmp_path / "pred" / name).unlink()
    (tmp_path / "gt" / "b.nii.gz").unlink()
    with pytest.raises(SystemExit, match="no ground truth for: b"):
        run("evaluate", "--pred", tmp_path / "pred", "--gt", tmp_path / "gt", "--output", tmp_path / "wrong")
    z = torch.polar(phantom([8, *SIZE]), phantom([8, *SIZE], 1))
    nifti(tmp_path / "z.nii.gz", z)
    nifti(tmp_path / "z2.nii.gz", z * 0.9)
    run("evaluate", "--pred", tmp_path / "z2.nii.gz", "--gt", tmp_path / "z.nii.gz", "--output", tmp_path / "complex")
