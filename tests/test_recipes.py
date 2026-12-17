"""Every recipe parses, has a setting its architecture supports and instantiates; every `tested` one trains a few steps on a
phantom with shrunken sizes and its loss falls. SHRINK is the one table of what is made small: {dotted path: value} per recipe."""
import copy
import json
import re

import nibabel as nib
import numpy as np
import pytest
import torch
import yaml
from lightning import Callback
from lightning.fabric.utilities.apply_func import move_data_to_device
from scipy.ndimage import gaussian_filter

from patternenhancer.Bridge.MainEngine import Engine
from patternenhancer.Bridge.Registry import Setting, get_arch, recipes
from patternenhancer.Bridge.Registry.cards import RECIPE_STATUS

RECIPES = recipes()
NAMES = sorted(n for n in RECIPES if not n.startswith("pcct-"))  # those are tested in test_pcct.py
TESTED = [n for n in NAMES if RECIPES[n].status == "tested"]
# a tested recipe whose architecture does not declare the setting yet: the test fails (strictly) once that is fixed
KNOWN_GAPS = {}
HEAVY = {"moco-reco-paper", "centre-ksp-moco-paper", "dualspace-resnet-paper", "shuffleunet-eusipco-paper",
         "shuffleunet-beyondnyquist-paper"}  # more than a second to build at full size
CONE = {"pd-unet-ct-cone-sparse-view", "pd-unet-ct-cone-paper"}  # ASTRA needs CUDA

TRAINER = {"max_epochs": 6, "accelerator": "cpu", "devices": 1, "precision": 32, "logger": False, "enable_progress_bar": False,
           "enable_model_summary": False, "enable_checkpointing": False, "log_every_n_steps": 1}
SMALL_RESNET = {"res_blocks": 1, "starting_nfeatures": 4, "res_drop_prob": 0.0}
SMALL_CT_RESNET = {**SMALL_RESNET, "out_act": None, "forwardV": 1}
VOLUMES = "@VOLUMES@"  # replaced by a folder of two small NIfTI volumes
FASTMRI = "@FASTMRI@"  # and this by a folder with one small multi-coil file in the fastMRI layout


@pytest.fixture(autouse=True, scope="module")
def few_threads():
    """Tiny tensors: ten threads on a busy node only make every step wait for the others."""
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def phantoms(size, window=None, length=4):
    extra = {"window": window} if window else {}
    return {"train": {"type": "phantom", "size": size, "length": length, **extra},
            "val": {"type": "phantom", "size": size, "length": 2, "seed": 1, **extra}, "batch_size": 2}


def small(size, window=None, **paths):
    """The common shrink: phantoms of `size`, the operator sized to them, a learning rate that moves in 16 steps."""
    return {"data": phantoms(size, window), "model.lr": 3e-3, "model.scheduler": None, "model.optimiser_args": None,
            "model.physics.img_size": size, **paths}


def geometry(kind, size, **extra):
    """A small CT geometry (lengths in mm, as in Cargo/geometries) in place of the named file."""
    base = {"type": kind, "img_size": size, "n_angles": 36, "arc": 360 if kind == "ct-fan" else 180, "n_detectors": 48,
            "detector_spacing": 1.0, "pixel_spacing": 1.0}
    return base | ({"source_distance": 100.0, "detector_distance": 40.0} if kind == "ct-fan" else {}) | extra


S2, S3, HU = [32, 32], [16, 16, 16], (0.0, 0.04)  # HU: the phantom as attenuation in 1/mm
UNET3D = {"wf": 2, "depth": 3}
PD = {"image_factor": 0.0254, "n_dual": 3}
SHRINK_CONE = small(S3, HU, **{
        "model.arch_args": {**PD, "dim": 3, "y_norm": "zscore-column"},
        "model.physics": {"type": "ct-cone", "img_size": S3, "n_detectors": [24, 24], "source_distance": 60.0,
                          "detector_distance": 40.0, "n_angles": 24, "arc": 360, "pixel_spacing": 1.0, "detector_spacing": 1.5},
        "model.pattern": {"type": "sparse-view", "n_angles": 24, "arc": 360, "every": 4}})
SHRINK = {
    "reconresnet-2d-varden1d30": small(S2, **{"model.arch_args": SMALL_RESNET, "model.pattern": {"type": "varden1d", "fraction": 0.3}}),
    "reconresnet-2d-cartesian-multicoil": small(S2, **{"model.arch_args": SMALL_RESNET, "model.coils": {"coils": 3}}),
    "reconresnet-2d-fastmri-multicoil": {
        **small(S2, **{"model.arch_args": SMALL_RESNET}),
        "data": {"train": {"type": "fastmri", "root": FASTMRI, "size": 32}, "val": {"type": "fastmri", "root": FASTMRI, "size": 32},
                 "batch_size": 2}},
    "reconresnet-2d-radial": small(S2, **{"model.arch_args": SMALL_RESNET, "model.pattern": {"type": "golden-angle", "spokes": 12}}),
    "reconresnet-2d-spiral": small(S2, **{"model.arch_args": SMALL_RESNET, "model.pattern": {"type": "spiral", "arms": 4, "turns": 3}}),
    "reconresnet-3d-stack-of-stars": small(S3, **{"model.arch_args": {**SMALL_RESNET, "is3D": True, "starting_nfeatures": 4},
                                                  "model.pattern": {"type": "golden-angle", "spokes": 8}}),
    "fourier-pdnet-2d-cartesian-complex": small([24, 24], **{"model.arch_args": {"complex_primal": True, "n_primary": 2, "n_dual": 2,
                                                                          "n_iterations": 2},
                                                   "model.pattern": {"type": "varden1d", "fraction": 0.5}}),
    "pd-unet-ct-fan-sparse-view": small(S2, HU, **{"model.arch_args": PD, "model.physics": geometry("ct-fan", S2),
                                                   "model.pattern": {"type": "sparse-view", "n_angles": 36, "arc": 360, "every": 4}}),
    "pd-unet-ct-fan-limited-angle": small(S2, HU, **{"model.arch_args": {**PD, "angular_padding": "replicate"},
                                                     "model.physics": geometry("ct-fan", S2),
                                                     "model.pattern": {"type": "limited-angle", "n_angles": 36, "arc": 360,
                                                                       "degrees": 150, "start": 0}}),
    "reconresnet-ct-parallel-lowdose": small(S2, HU, **{"model.arch_args": SMALL_CT_RESNET, "model.physics": geometry("ct-parallel", S2),
                                                        "model.pattern": {"type": "full", "n_angles": 36, "arc": 180}}),
    "pd-unet-ct-fan-limited-view": small(S2, HU, **{"model.arch_args": PD, "model.physics": geometry("ct-fan", S2),
                                                    "model.pattern": {"type": "limited-view", "n_angles": 36, "arc": 360, "count": 9}}),
    "pd-unet-ct-fan-truncated": small(S2, HU, **{"model.arch_args": PD, "model.physics": geometry("ct-fan", S2, n_detectors=34)}),
    "pd-unet-ct-cone-sparse-view": SHRINK_CONE,
    "reconresnet-3d-cartesian-poisson": small(S3, **{"model.arch_args": {**SMALL_RESNET, "is3D": True}, "model.pattern.pool": 4}),
    "reconresnet-2d-mri-denoise": small(S2, **{"model.arch_args": SMALL_RESNET, "model.physics": {"type": "identity"}}),
    "reconresnet-ct-mtf-blur": small(S2, (-1000.0, 1000.0), **{"model.arch_args": SMALL_CT_RESNET}),
    "unet3d-sr-kspace-3d": small(S3, **{"model.arch_args": UNET3D}),
    "unet3d-sr-image-3d": small(S3, **{"model.arch_args": UNET3D}),
    "unet3d-sr-cross-scale": {"data": phantoms(S3), "model.lr": 3e-3, "model.arch_args": UNET3D,
                              "model.physics.operators": [{"type": "sr-image", "img_size": S3, "factor": f} for f in (2, 3)],
                              "model.pattern.n": 2, "model.loss": "l1"},
    "ddos-unet-dynamic-sr": {
        "data": {"train": {"type": "dynamic", "root": VOLUMES, "synthetic": {"n_timepoints": 4}, "patch_size": [8, 16, 16]},
                 "val": {"type": "dynamic", "root": VOLUMES, "synthetic": {"n_timepoints": 3}, "patch_size": [8, 16, 16]},
                 "batch_size": 2},
        "model.lr": 3e-3, "model.physics.img_size": [8, 16, 16], "model.physics.fraction": 0.25,
        "model.arch_args": {"wf": 2, "depth": 3}},
}

PAIRS = {"data": {"train": {"type": "pairs", "input": VOLUMES, "gt": VOLUMES, "mode": "patches", "patch_size": [8, 16, 16],
                            "per_volume": 4},
                  "val": {"type": "pairs", "input": VOLUMES, "gt": VOLUMES, "mode": "patches", "patch_size": [8, 16, 16],
                          "per_volume": 2, "fixed": True}, "batch_size": 2},
         "model.lr": 3e-3, "model.scheduler": None, "model.physics.img_size": [8, 16, 16]}
TINY3D = {"model.arch_args": {"wf": 2, "depth": 3}}
PDSMALL = {"n_primary": 2, "n_dual": 2, "n_iterations": 2}
# the recipes that are not tested: trained too, but only in the slow tests; their patterns are the fixtures of the full size
SHRINK_PAPER = {
    "reconresnet-paper-varden1d": small(S2, **{"model.arch_args": SMALL_RESNET, "model.pattern": {"type": "varden1d", "fraction": 0.3}}),
    "reconresnet-paper-radial": small(S2, **{"model.arch_args": SMALL_RESNET, "model.pattern": {"type": "golden-angle", "spokes": 12}}),
    "reconresnet-paper-uniform": small(S2, **{"model.arch_args": SMALL_RESNET, "model.pattern": {"type": "uniform", "step": 4}}),
    "ksp-reconresnet-paper": small(S2, **{"model.arch_args": SMALL_RESNET, "model.pattern": {"type": "varden1d", "fraction": 0.3}}),
    "dualspace-resnet-paper": small(S2, **{"model.arch_args": {**SMALL_RESNET, "connect_mode": "serial", "post_interp_convtrans": True},
                                           "model.pattern": {"type": "varden1d", "fraction": 0.3}}),
    "fourier-pdnet-thermometry-varden2d10": small(S2, **{"model.arch_args": {"complex_primal": True, **PDSMALL}, "model.phase": {},
                                                         "model.pattern": {"type": "varden2d", "fraction": 0.25}}),
    "fourier-pdunet-thermometry-varden2d10": small(S2, **{"model.arch_args": {"complex_primal": True, **PDSMALL}, "model.phase": {},
                                                          "model.pattern": {"type": "varden2d", "fraction": 0.25}}),
    "pd-unet-mri-radial-sinogram-paper": small(S2, **{"model.physics.spokes": 8}),
    "pd-unet-ct-fan-paper": small(S2, HU, **{"model.arch_args": PD, "model.physics": geometry("ct-fan", S2),
                                             "model.pattern": {"type": "sparse-view", "n_angles": 36, "arc": 360, "every": 4}}),
    "pd-net-ct-fan-paper": small(S2, HU, **{"model.arch_args": {**PD, **PDSMALL}, "model.physics": geometry("ct-fan", S2),
                                            "model.pattern": {"type": "sparse-view", "n_angles": 36, "arc": 360, "every": 4}}),
    "pd-unet-ct-parallel-paper": small(S2, HU, **{"model.arch_args": PD, "model.physics": geometry("ct-parallel", S2),
                                                  "model.pattern": {"type": "sparse-view", "n_angles": 36, "arc": 180, "every": 4}}),
    "pd-net-ct-parallel-paper": small(S2, HU, **{"model.arch_args": {**PD, **PDSMALL}, "model.physics": geometry("ct-parallel", S2),
                                                 "model.pattern": {"type": "sparse-view", "n_angles": 36, "arc": 180, "every": 4}}),
    "pd-unet-ct-cone-paper": SHRINK_CONE,
    "shuffleunet-eusipco-paper": {**PAIRS, "model.arch_args": {"num_features": 4, "n_levels": 2}},
    "shuffleunet-beyondnyquist-paper": {**PAIRS, "model.arch_args": {"num_features": 4, "n_levels": 2}},
    "unet3d-beyondnyquist-paper": {**PAIRS, **TINY3D},
    "unet-mss-beyondnyquist-paper": {**PAIRS, **TINY3D},
    "rrdb-beyondnyquist-paper": PAIRS,
    "spsr-beyondnyquist-paper": PAIRS,
    "ftdyn-unet3d-paper": {**PAIRS, **TINY3D},
    "ftdyn-subject-finetune": {**PAIRS, **TINY3D},
    "ddos-unet-paper": {**SHRINK["ddos-unet-dynamic-sr"], "model.physics.legacy_scale": True},
    "centre-ksp-moco-paper": small(S2, **{"model.arch_args": {**SMALL_RESNET, "res_blocks": 2}, "model.pattern": {"type": "motion", "segments": 4}, "model.physics": None}),
    "moco-reco-paper": small(S2, **{"model.arch_args": {**SMALL_RESNET, "res_blocks": 2}, "model.pattern": {"type": "motion", "segments": 4}, "model.physics": None}),
}


ALL = {**SHRINK, **SHRINK_PAPER}


def load(name):
    return yaml.safe_load(RECIPES[name].path.read_text())


def shrunk(name):
    config = copy.deepcopy(load(name))
    config["trainer"] = TRAINER
    for path, value in ALL[name].items():
        *parents, key = path.split(".")
        node = config
        for p in parents:
            node = node.setdefault(p, {})
        node[key] = copy.deepcopy(value)
    return config


def fastmri_file(folder):
    """One multi-coil file: 4 slices, 3 coils, k-space of 64 x 32 (twice the readout) for images of 32 x 32."""
    import h5py

    from patternenhancer.Engineering.datasets.phantom import Phantom
    from patternenhancer.Engineering.physics.fft import fftc
    from patternenhancer.Engineering.physics.multicoil import simulate_coil_maps

    data = Phantom((32, 32), 4)
    x = torch.nn.functional.pad(torch.stack([data[i]["x"] for i in range(4)]), (0, 0, 16, 16))
    folder.mkdir()
    with h5py.File(folder / "scan.h5", "w") as f:
        f["kspace"] = fftc(simulate_coil_maps([64, 32], 3, seed=0) * x).numpy()
        f["reconstruction_rss"] = x[:, 0, 16:48].numpy()


def write(config, tmp_path):
    folder = tmp_path / "volumes"
    folder.mkdir()
    for i in range(2):  # for the recipes that read files
        blobs = gaussian_filter(np.random.default_rng(i).random((16, 16, 8), dtype=np.float32), 2)  # smooth, so SSIM has structure
        nib.save(nib.Nifti1Image(blobs / blobs.max() * 0.9 + 0.1, np.eye(4)), folder / f"v{i}.nii.gz")
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(config).replace(VOLUMES, str(folder)).replace(FASTMRI, str(tmp_path / "fastmri")))
    if FASTMRI in yaml.safe_dump(config):
        fastmri_file(tmp_path / "fastmri")
    return path


class Losses(Callback):
    def __init__(self):
        self.values = []

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        self.values.append(float(outputs["loss"]))


@pytest.mark.parametrize("name", NAMES)
def test_recipe_head_and_setting(name):
    recipe, config = RECIPES[name], load(name)
    assert recipe.status in RECIPE_STATUS
    assert config["recipe"].keys() <= {"status", "setting", "paper", "notes"}
    supported = get_arch(recipe.arch)[0].capability.supports(recipe.setting)
    if name in KNOWN_GAPS:
        assert not supported, f"{name}: the gap is closed, remove it from KNOWN_GAPS"
    else:
        assert supported, f"{recipe.arch} does not support {recipe.setting}"
    if recipe.status == "reproduces-paper":
        assert "not run to the end yet" in config["recipe"]["notes"].lower()
    if recipe.status == "tested":
        assert name in SHRINK, f"{name} is tested but has no smoke-training entry in SHRINK"


@pytest.mark.parametrize("name", [pytest.param(n, marks=[pytest.mark.slow] * (n in HEAVY)) for n in NAMES])
def test_recipe_instantiates(name, tmp_path):
    """The recipe as it is: LightningCLI accepts every key, the architecture and the operator are built at full size."""
    if name in CONE and not torch.cuda.is_available():
        pytest.skip("ASTRA needs CUDA")
    config = {**load(name), "trainer": TRAINER}
    # without an output folder Lightning saves config.yaml into the current directory (it once landed in the repository)
    cli = Engine([f"--config={write(config, tmp_path)}", f"--trainer.default_root_dir={tmp_path}"]).engage(run=False)
    assert cli.model.hparams.arch == RECIPES[name].arch
    assert cli.datamodule.configs["train"] or cli.datamodule.configs["val"]
    if load(name)["trainer"]["precision"] == "16-mixed":  # the gradient scaler has no complex kernel
        assert not any(p.is_complex() for p in cli.model.parameters())


def trains(name, tmp_path):
    config = shrunk(name)
    if name in CONE:
        config["trainer"] = {**TRAINER, "accelerator": "gpu"}
    # without an output folder Lightning saves config.yaml into the current directory (it once landed in the repository)
    cli = Engine([f"--config={write(config, tmp_path)}", f"--trainer.default_root_dir={tmp_path}"]).engage(run=False)
    losses = Losses()
    cli.trainer.callbacks.append(losses)
    cli.datamodule.setup("fit")
    device = "cuda" if name in CONE else "cpu"
    cli.model.to(device)
    # one batch, simulated once (epoch 1's masks and noise): the loss is read on it before and after training
    batch = cli.model.measure(move_data_to_device(next(iter(cli.datamodule.train_dataloader())), device))

    def fixed_loss():
        """In training mode, on a copy: the running statistics of the norm layers lag behind a few steps, but dropout is seeded."""
        model = copy.deepcopy(cli.model).to(device).train()
        with torch.no_grad(), torch.random.fork_rng(devices=[device] if device == "cuda" else []):
            torch.manual_seed(0)
            return float(model._supervised(copy.deepcopy(batch))[0])

    before = fixed_loss()
    cli.trainer.fit(cli.model, cli.datamodule)
    after = fixed_loss()
    assert len(losses.values) >= 12 and all(np.isfinite(losses.values)) and np.isfinite(before)
    assert after < before, f"{name}: {before:.4g} -> {after:.4g} on the same batch"


def marked(name, *extra):
    return pytest.param(name, marks=[*extra, *([pytest.mark.gpu] if name in CONE else [])])


@pytest.mark.parametrize("name", [marked(n) for n in TESTED])
def test_tested_recipe_trains_and_its_loss_falls(name, tmp_path):
    if name in CONE and not torch.cuda.is_available():
        pytest.skip("ASTRA needs CUDA")
    trains(name, tmp_path)


@pytest.mark.slow
@pytest.mark.parametrize("name", [marked(n) for n in sorted(SHRINK_PAPER)])
def test_paper_recipe_trains_when_shrunk(name, tmp_path):
    """Pattern, sizes and widths are replaced; what is checked is that the rest of the recipe runs: losses, norm, data type."""
    if name in CONE and not torch.cuda.is_available():
        pytest.skip("ASTRA needs CUDA")
    trains(name, tmp_path)


def test_every_recipe_has_a_smoke_entry_only_if_it_exists():
    assert set(ALL) <= set(NAMES) and not set(SHRINK) & set(SHRINK_PAPER)
    assert {n for n in NAMES if RECIPES[n].status != "experimental"} <= set(ALL) | {"reconresnet-2d-varden1d30"}


@pytest.mark.parametrize("name", NAMES)
def test_data_config_builds_and_gives_an_item(name, tmp_path):
    """The `data` of the recipe, with its folders swapped for two small volumes: every key is one the dataset knows."""
    from patternenhancer.Engineering.datasets import build_dataset

    write({}, tmp_path)
    for config in load(name)["data"].values():
        if not isinstance(config, dict):
            continue
        config = {k: v for k, v in config.items() if k not in ("split_csv", "split", "units")}
        if config["type"] == "fastmri":
            if not (tmp_path / "fastmri").exists():
                fastmri_file(tmp_path / "fastmri")
            config["size"] = 32
        for key in ("root", "input", "gt", "static"):
            if key in config:
                config[key] = str(tmp_path / ("fastmri" if config["type"] == "fastmri" else "volumes"))
        item = build_dataset(config)[0]
        assert item["x"].ndim >= 3


def test_fixture_masks_fit_the_operators():
    from patternenhancer.Engineering.physics import build_physics
    from patternenhancer.Engineering.simulate.patterns import make_pattern

    fixtures = [n for n in NAMES if (load(n)["model"].get("pattern") or {}).get("type") == "fixture"]
    assert len(fixtures) >= 5
    for name in fixtures:
        model = load(name)["model"]
        shape = build_physics(model["physics"]).img_size
        assert make_pattern(model["pattern"], shape, 0), name


@pytest.mark.parametrize("name", NAMES)
def test_documented_setting_overrides_are_complete(name):
    """`--recipe='{...}'` replaces the whole head, so the card of an overridden run has only what the override says."""
    text = RECIPES[name].path.read_text()
    for given in re.findall(r"--recipe='(.*?)'", text):
        setting = json.loads(given)["setting"]
        assert setting.keys() >= {k for k, v in load(name)["recipe"]["setting"].items() if k != "params"}, name
        assert get_arch(RECIPES[name].arch)[0].capability.supports(Setting.from_dict(setting)) or name in KNOWN_GAPS


def test_ct_projection_recipes_resample_the_slices_and_keep_the_absolute_level():
    """A centre crop of 512 x 512 slices cuts the body at the border of the image. A sigmoid times the peak of the noisy input, behind
    an instance norm, gives the attenuation of the noisiest pixel."""
    for name in TESTED:
        config = load(name)
        if config["recipe"]["setting"]["modality"] != "ct" or not config["model"]["physics"]["type"].startswith("ct-"):
            continue
        for data in (config["data"]["train"], config["data"]["val"]):
            assert "crop" not in data, name
        if config["model"]["arch"] != "reconresnet":
            continue
        engine = Engine([f"--config={RECIPES[name].path}", "--trainer.logger=false", "--trainer.accelerator=cpu", "--trainer.precision=32",
                         f"--model.arch_args={json.dumps({**config['model']['arch_args'], 'res_blocks': 1, 'starting_nfeatures': 4})}"]
                        ).engage(run=False).model.eval()
        x0 = 0.02 + 0.002 * torch.rand(1, 1, 32, 32, generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            low, high = (engine.net(v / 0.03) * 0.03 for v in (x0, x0 + 0.002))
        assert (high - low).mean() == pytest.approx(0.002, rel=1e-3), name


def test_noise_aware_recipes_do_not_put_the_noise_back():
    for name in TESTED:
        model = load(name)["model"]
        assert not (model.get("noise") and model.get("dc") == "hard"), name


def test_pcct_outputs_are_not_rounded_to_several_hu():
    config = load("pcct-unet3d")
    dtype = {"16-mixed": torch.float16, "bf16-mixed": torch.bfloat16, 32: torch.float32}[config["trainer"]["precision"]]
    low, high = config["model"]["window"]
    tissue = torch.linspace(0, 900, 2000)
    rounded = ((tissue - low) / (high - low)).to(dtype).float() * (high - low) + low
    assert (rounded - tissue).abs().max() < 2  # bf16: up to 8 HU above 1023 HU, 4 HU below


def test_recipes_pass_the_checks_of_simulate_at_their_own_size():
    """The operators, patterns and noise of the new small recipes as they are, not shrunk."""
    from patternenhancer.Engineering.datasets.phantom import Phantom
    from patternenhancer.Engineering.simulate import Simulator
    from patternenhancer.Engineering.simulate.checks import run_checks

    for name in ("pd-unet-ct-fan-limited-view", "pd-unet-ct-fan-truncated", "reconresnet-3d-cartesian-poisson", "reconresnet-2d-mri-denoise",
                 "reconresnet-ct-mtf-blur"):
        model = load(name)["model"]
        simulator = Simulator(**{k: model[k] for k in ("physics", "pattern", "noise", "fine", "phase") if k in model})
        window = (-1000, 1000) if name.endswith("blur") else (0, 0.04) if "-ct-" in name else None
        x = Phantom(getattr(simulator.physics, "img_size", None) or (256, 256), 1, window=window)[0]["x"][None]
        assert run_checks(simulator, simulator(x, [3])), name
