"""The photon-counting CT package: cohort, zero-shot models, recipes, and a DICOM series through the whole chain."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pydicom
import pytest
import torch
import yaml
from deepinv.models import DRUNet
from huggingface_hub import try_to_load_from_cache
from pydicom.dataset import FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from patternenhancer.Bridge import cli
from patternenhancer.Bridge.AuxiliaryEngines.Inference import super_resolve
from patternenhancer.Bridge.AuxiliaryEngines.ReconEngine import ReconEngine
from patternenhancer.Bridge.finetune import plan_chain
from patternenhancer.Bridge.MainEngine import Engine
from patternenhancer.Bridge.Registry import (
    Setting,
    WeightCard,
    build_model,
    get_arch,
    load_engine,
    recipes,
    save_weight,
)
from patternenhancer.Bridge.Registry.arch import _ARCHS, Arch, Capability
from patternenhancer.Bridge.WarpDrives.DeepInverse._common import WEIGHTS
from patternenhancer.Engineering.datasets import cohort, io
from patternenhancer.Engineering.datasets.phantom import Phantom
from patternenhancer.Engineering.datasets.volumes import list_files
from patternenhancer.Engineering.physics import build_physics
from patternenhancer.Engineering.physics.calibration import ct_image_noise
from patternenhancer.Engineering.simulate import Simulator
from patternenhancer.executors.SuperRes import pcct

NORMAL = np.array([0, -np.sin(0.2), np.cos(0.2)])  # a tilted gantry
COLUMN = np.array([0, np.cos(0.2), np.sin(0.2)])


def write_series(folder, hu, step, pixel=0.4, patient="Rossi^Maria", skip=(), uid=None, **tags):
    """`hu` (slices, rows, columns) as a CT series of one file per slice."""
    folder.mkdir(parents=True, exist_ok=True)
    uid, frame, study = uid or generate_uid(), generate_uid(), generate_uid()
    for k, image in enumerate(np.asarray(hu)):
        if k in skip:
            continue
        ds = pydicom.Dataset()
        ds.SOPClassUID, ds.SOPInstanceUID = "1.2.840.10008.5.1.4.1.1.2", generate_uid()
        ds.PatientName, ds.PatientID, ds.Modality = patient, f"ID-{patient}", "CT"
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, uid, frame
        ds.ImagePositionPatient = [round(float(v), 6) for v in np.array([-30.0, -20, 100]) + NORMAL * k * step]
        ds.ImageOrientationPatient = [1, 0, 0, *COLUMN]
        ds.PixelSpacing, ds.SliceThickness = [pixel, pixel], step
        ds.Rows, ds.Columns = image.shape
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit, ds.PixelRepresentation = 15, 0
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        ds.PixelData = np.round(image + 1024).clip(0).astype(np.uint16).tobytes()
        for key, value in tags.items():
            setattr(ds, key, value)
        ds.file_meta = FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        pydicom.dcmwrite(folder / f"{uid[-6:]}-{k:03d}.dcm", ds, enforce_file_format=True)
    return uid


# --- cohort ---

def patients(n=120, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        anatomy = ("chest", "abdomen", "spine")[i % 3]
        scanner = ("A", "B", "C")[i % 7 % 3]
        stent = "yes" if anatomy == "chest" and rng.random() < 0.3 else "no"
        for s in range(1 + i % 3):
            rows.append({"patient": f"p{i}", "series": f"ser-{i:04d}-{s}", "anatomy": anatomy, "stent": stent,
                         "contrast": "yes" if anatomy == "chest" else "no", "scanner": "C" if i == 1 and s else scanner})
    return pd.DataFrame(rows)


def test_split_keeps_patients_together_and_strata_in_proportion():
    table = cohort.split_cohort(patients(), holdout="C", seed=3)
    assert (table[table.split != "unused"].groupby("patient").split.nunique() == 1).all()
    assert set(table[table.split == "heldout"].scanner) == {"C"}
    held = set(table[table.scanner == "C"].patient)
    assert not held & set(table[table.split.isin(["train", "val", "test"])].patient)
    assert "p1" in held and "unused" in set(table[table.patient == "p1"].split)  # its scan on the other scanner
    people = table[~table.patient.isin(held)].drop_duplicates("patient")
    for _, stratum in people.groupby(["scanner", "anatomy"]):
        assert abs((stratum.split == "train").sum() - 0.7 * len(stratum)) <= 2
        assert abs((stratum.split == "test").sum() - 0.15 * len(stratum)) <= 1.5
    # the seed decides, not the order of the rows
    again = cohort.split_cohort(patients().sample(frac=1, random_state=1), holdout="C", seed=3)
    assert dict(zip(again.series, again.split)) == dict(zip(table.series, table.split))
    other = cohort.split_cohort(patients(), holdout="C", seed=4)
    assert dict(zip(other.series, other.split)) != dict(zip(table.series, table.split))


def test_split_command_feeds_the_datasets(tmp_path, capsys):
    table = patients(40)
    table.to_csv(tmp_path / "cohort.csv", index=False)
    for name in table.series:
        (tmp_path / "data" / name).mkdir(parents=True)
    cli.main(["cohort", "split", "--csv", str(tmp_path / "cohort.csv"), "--output", str(tmp_path / "out"),
              "--holdout-scanner", "B"])
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    found = {s: {f.name for f in list_files(tmp_path / "data" / "*", tmp_path / "out" / "splits.csv", s)}
             for s in ("train", "val", "test", "heldout")}
    assert {s: len(v) for s, v in found.items()} == {s: summary["series"][s] for s in found}
    assert found["heldout"] == set(table[table.scanner == "B"].series)
    assert not found["train"] & found["test"]
    assert summary["patients_by"]["stent"].keys() >= {"no / train"}


def test_split_refuses_bad_tables(tmp_path):
    table = patients(6)
    with pytest.raises(ValueError, match="no column stent"):
        cohort.split_cohort(table.drop(columns="stent"))
    with pytest.raises(ValueError, match="no series from scanner 'Z'"):
        cohort.split_cohort(table, holdout="Z")
    with pytest.raises(ValueError, match="empty cells in stent"):
        cohort.split_cohort(table.assign(stent=[None, *table.stent[1:]]))
    table["series"] = [f"ct_{i}" for i in range(len(table))]  # ct_1 is part of ct_10
    with pytest.raises(ValueError, match="part of"):
        cohort.write_split(cohort.split_cohort(table), tmp_path)


def test_audit_finds_problems_and_hides_names(tmp_path):
    root, hu = tmp_path / "pacs", np.zeros((6, 8, 8))
    write_series(root / "Rossi Maria" / "thin", hu, 0.4, ConvolutionKernel="Br64", ManufacturerModelName="PCCT", DeviceSerialNumber="SN-77")
    write_series(root / "Rossi Maria" / "thick", hu, 3.0, ConvolutionKernel="Br40", SeriesDescription="Rossi M. cor")
    write_series(root / "Verdi" / "mixed", hu, 1.0, patient="Verdi", skip=(3,))
    write_series(root / "Verdi" / "mixed", hu, 1.0, patient="Verdi", ContrastBolusAgent="Iomeprol")
    cli.main(["cohort", "audit", "--root", str(root), "--output", str(tmp_path / "out"), "--links"])
    text = (tmp_path / "out" / "audit.csv").read_text()
    assert not any(name in text for name in ("Rossi", "Verdi", "Maria", "Iomeprol", "SN-77"))
    table = pd.read_csv(tmp_path / "out" / "audit.csv", keep_default_na=False)
    assert len(table) == 4 and table.patient.nunique() == 2
    assert sorted(len(d) for d in table.device) == [0, 0, 0, 8]
    assert sorted(table.increment_mm) == [0.4, 1.0, 1.0, 3.0]
    assert sorted(table.problem) == ["", "", "", "missing slices"] and list(table.contrast).count("yes") == 1
    with pytest.raises(SystemExit, match="must not be mixed"):
        cli.main(["cohort", "audit", "--root", str(root), "--output", str(tmp_path / "out"), "--links"])
    links = sorted((tmp_path / "out" / "series").iterdir())
    assert {p.name for p in links} == set(table[table.problem == ""].series)
    assert {io.read(p).data.shape for p in links} == {(6, 8, 8)}  # also the one that shared its folder


# --- a whole series ---

def engine_for(arch="interpolation", size=(32, 32, 32), spacing=(0.4, 0.4, 0.4), kind="sr-ct", arch_args=None, **degradation):
    return ReconEngine(arch, arch_args=arch_args, physics={"type": kind, "img_size": list(size), "spacing": list(spacing),
                                                           **degradation}, norm="window", window=(-1024, 3071)).eval()


@pytest.mark.parametrize("increment, factor", [(1.6, 1), (1.0, 1), (1.2, 2)])
def test_super_resolve_puts_every_voxel_where_it_belongs(increment, factor):
    """A ramp keeps its values under averaging and linear interpolation: a shift of 0.1 voxel would show as 2 HU."""
    degradation = {"slice_fwhm": increment, "slice_increment": increment, "blur": {"fwhm": 0.6}, "factor": factor}
    truth = build_physics({"type": "sr-ct", "img_size": (60, 40, 56), "spacing": (0.4, 0.3, 0.3), **degradation})
    d, h, w = torch.meshgrid(*(torch.arange(n).float() for n in (60, 40, 56)), indexing="ij")
    x = -1000 + 20 * d + 3 * h - 2 * w
    affine = np.array([[0, -0.3, 0, 5], [-0.3, 0, 0, 7], [0, 0, 0.4, -30], [0, 0, 0, 1.0]])
    low = io.Volume(truth.A(x[None, None])[0, 0], truth.lr_affine(affine), (increment, 0.3 * factor, 0.3 * factor))
    out = super_resolve(engine_for(spacing=(0.4, 0.3, 0.3), **degradation), low)
    assert out.data.shape == x.shape and out.spacing == pytest.approx((0.4, 0.3, 0.3))
    assert np.allclose(out.affine, affine)
    inside = (slice(6, -6),) * 3
    assert (out.data - x)[inside].abs().max() < 1.0  # includes -1000 HU: no magnitude anywhere


def test_super_resolve_refuses_what_the_model_was_not_made_for():
    engine = engine_for(slice_fwhm=1.6)
    low = io.Volume(torch.zeros(8, 16, 16), np.diag([0.4, 0.4, 3.0, 1]), (3.0, 0.4, 0.4))
    with pytest.raises(ValueError, match="3 mm apart; this model is for 1.6 mm"):
        super_resolve(engine, low)
    with pytest.raises(ValueError, match="simple ratio"):
        super_resolve(engine_for(slice_fwhm=0.4 * 3.1415), low)


def test_physics_networks_run_patchwise():
    torch.manual_seed(0)
    low = io.Volume(torch.rand(5, 16, 20) * 1000 - 500, np.diag([0.4, 0.4, 1.6, 1]), (1.6, 0.4, 0.4))
    for arch, kind, extra in (("pd-unet", "sr-ct", {}), ("fourier-pdunet", "sr-ct-fourier", {"pad": 4})):
        engine = engine_for(arch, (16, 16, 16), kind=kind, slice_fwhm=1.6, **extra,
                            arch_args={"dim": 3, "angular_padding": "replicate", "n_iterations": 1})
        own = engine.physics
        out = super_resolve(engine, low)
        assert out.data.shape == (20, 16, 20) and out.data.isfinite().all() and engine.physics is own


def test_dicom_series_in_and_out(tmp_path, capsys):
    """Thick slices as DICOM -> `infer` with a weight folder -> a derived series on the finer grid, in HU, at the same place."""
    x = Phantom((40, 48, 48), length=1, n_ellipses=20, window=(-1000, 1000))[0]["x"]
    physics = build_physics({"type": "sr-ct", "img_size": (40, 48, 48), "spacing": 0.4, "slice_fwhm": 1.6})
    write_series(tmp_path / "thick", physics.A(x[None])[0, 0].numpy(), 1.6, SeriesDescription="thick")
    cli.main(["pcct", "zero-shot", "--models", "pcct-interpolation", "--output", str(tmp_path / "weights")])
    weight = tmp_path / "weights" / "pcct-interpolation-linear"
    cli.main(["infer", "--weight", str(weight), "--input", str(tmp_path / "thick"), "--output", str(tmp_path / "sr"),
              "--device", "cpu"])
    before, after = io.read(tmp_path / "thick"), io.read(tmp_path / "sr")
    assert after.data.shape == (40, 48, 48) and after.spacing == pytest.approx((0.4, 0.4, 0.4), abs=1e-4)
    assert np.allclose(physics.lr_affine(after.affine), before.affine, atol=1e-3)
    assert torch.allclose(after.data, physics.init(before.data[None, None])[0, 0], atol=30)  # only the patch borders differ
    assert after.data.min() < -990 and abs(float((after.data - x[0]).mean())) < 5  # HU kept, air included
    header = pydicom.dcmread(sorted((tmp_path / "sr").rglob("*.dcm"))[0])
    assert list(header.ImageType) == ["DERIVED", "SECONDARY"] and "research use only" in header.SeriesDescription
    assert "interpolation/" in header.DerivationDescription


# --- zero-shot models ---

@pytest.mark.slow
def test_drunet_in_3d_starts_as_the_2d_network(tmp_path):
    with torch.device("meta"):
        flat = DRUNet(in_channels=1, out_channels=1, pretrained=None)
    flat = flat.to_empty(device="cpu")
    torch.manual_seed(0)
    for p in flat.parameters():
        torch.nn.init.normal_(p, std=0.5 / p[0].numel() ** 0.5)
    torch.save(flat.state_dict(), tmp_path / "w.pth")
    net = build_model("drunet-pnp", pretrained=str(tmp_path / "w.pth"), dim=3).net
    image = torch.rand(1, 1, 32, 32)
    with torch.no_grad():
        volume, reference = net(image[:, :, None].expand(-1, -1, 32, -1, -1), 0.1), flat(image, 0.1)
    assert reference.std() > 1e-4
    assert torch.allclose(volume[:, :, 16], reference, rtol=1e-3, atol=1e-4)


def test_zero_shot_models_need_weights(monkeypatch, tmp_path):
    physics = build_physics({"type": "sr-ct", "img_size": (16, 16, 16), "spacing": 0.4, "slice_fwhm": 1.6})
    x = torch.zeros(1, 1, 16, 16, 16)
    for name in ("drunet-pnp", "ram"):
        with pytest.raises(RuntimeError, match="no weights"):
            build_model(name)(x, y=physics.A(x), physics=physics)


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["drunet-pnp", "ram"])
def test_zero_shot_beats_trilinear(name):
    repo, file, revision = WEIGHTS[name.split("-")[0]]
    weights = try_to_load_from_cache(repo, file, revision=revision)
    if not torch.cuda.is_available() or not isinstance(weights, str):
        pytest.skip("needs CUDA and the published weights in HF_HOME")
    degradation = {"size": (64, 64, 64), "slice_fwhm": 1.6, "slice_profile": "trapezoid", "blur": {"fwhm": 0.8}}
    x = Phantom((64, 64, 64), length=1, seed=5, n_ellipses=40, window=(-1000, 1000))[0]["x"][None].cuda()
    error = {}
    for arch, arch_args in (("interpolation", None), (name, {"pretrained": weights})):
        engine = engine_for(arch, arch_args=arch_args, **degradation).cuda()
        y = ct_image_noise(engine.simulator.measure(x), None, torch.Generator("cuda").manual_seed(0), 20.0, 0.4, {"peak": 0.5})
        with torch.inference_mode():
            error[arch] = float((engine.reconstruct({"lr": y}) - x).square().mean().sqrt())
    assert error[name] < 0.9 * error["interpolation"], error


# --- recipes and the stage runner ---

RECIPES = {n: r for n, r in recipes().items() if n.startswith("pcct-")}
PD = {"dim": 3, "angular_padding": "replicate", "n_iterations": 1, "n_primary": 2, "n_dual": 2}
TINY = {  # architectures small enough for a few seconds on the CPU
    "pcct-unet3d": {"wf": 3, "depth": 2}, "pcct-unet-mss": {"wf": 3}, "pcct-rrdb": {"nDenseLayers": 2},
    "pcct-shuffleunet": {"d": 3, "num_features": 8, "n_levels": 2},
    "pcct-reconresnet": {"is3D": True, "out_act": None, "forwardV": 1, "res_blocks": 1, "starting_nfeatures": 4},
    "pcct-reconresnet-slicewise": {"out_act": None, "forwardV": 1, "res_blocks": 1, "starting_nfeatures": 4},
    "pcct-pd-net": {**PD, "init": "x0"}, "pcct-pd-unet": PD, "pcct-fourier-pdnet": {**PD, "init": "x0"}, "pcct-fourier-pdunet": PD,
}
QUICK = ["--trainer.accelerator=cpu", "--trainer.precision=32", "--trainer.enable_progress_bar=false", "--trainer.logger=false",
         "--trainer.enable_model_summary=false", "--data.num_workers=0", "--model.lr=3e-3",
         "--model.physics.img_size=[16,16,16]", "--recipe={status: experimental, setting: {modality: ct, task: sr, dim: 3d}}"]


def tiny_phantoms(length=8):
    common = {"type": "phantom", "size": [16, 16, 16], "window": [-1000, 1000]}
    return [f"--data.train={json.dumps({**common, 'length': length})}", f"--data.val={json.dumps({**common, 'length': 2, 'seed': 1})}"]


def test_recipes_share_everything_but_the_model():
    assert set(pcct.SCRATCH) | set(pcct.ZERO_SHOT) == set(RECIPES)
    base = yaml.safe_load(RECIPES[pcct.BASE].path.read_text())
    for name, recipe in RECIPES.items():
        config = yaml.safe_load(recipe.path.read_text())
        assert get_arch(recipe.arch)[0].capability.supports(recipe.setting), name
        assert recipe.setting.params == {"slice_fwhm": 1.6, "slice_increment": 1.6}
        if name != pcct.BASE:
            assert config["recipe"]["base"] == f"{pcct.BASE}.yaml" and config.keys() <= {"recipe", "model", "trainer"}
            # the gradient scaler of fp16 has no complex kernel, so these two run in bf16
            assert config.get("trainer") == ({"precision": "bf16-mixed"} if "fourier" in name else None), name
            assert config["model"].keys() <= {"arch", "arch_args", "physics"}
        physics = {k: v for k, v in config["model"].get("physics", base["model"]["physics"]).items() if k not in ("type", "pad")}
        assert physics == {k: v for k, v in base["model"]["physics"].items() if k != "type"}, name


@pytest.mark.slow
@pytest.mark.parametrize("name", pcct.SCRATCH)
def test_recipe_trains(name, tmp_path):
    steps = [f"--trainer.default_root_dir={tmp_path}", "--trainer.max_epochs=4", "--trainer.enable_checkpointing=false", f"--model.arch_args={json.dumps(TINY[name])}"]
    trained = Engine([f"--config={RECIPES[name].path}", *QUICK, *tiny_phantoms(), *steps]).engage(run=False)
    model, losses = trained.model, []
    assert model.hparams.arch == RECIPES[name].arch and model.hparams.window == [-1024, 3071]

    # the network sees measurements that belong to its image: A(normalised x) = normalised y, also in the Fourier domain
    x = next(iter(trained.datamodule.train_dataloader()))["x"]
    inputs, _ = model.norm.apply({"x": x, "y": model.physics.A(x), "x0": x}, model.physics)
    assert torch.allclose(model.physics.A(inputs["x"]), inputs["y"], atol=1e-4)

    # not the validation loss: in so few steps the running averages of a batch norm are still those of the initialisation
    model.log = lambda key, value, **_: losses.append(float(value)) if key == "train_loss" else None
    trained.trainer.fit(model, trained.datamodule)
    assert np.isfinite(losses).all() and np.mean(losses[-5:]) < np.mean(losses[:5]), losses


def test_fourier_noise_is_that_of_the_low_resolution_image():
    """Both operators must learn from scans with the same noise."""
    noise = {"type": "ct-image", "sigma": 30.0, "pixel_mm": 0.4, "nps": {"peak": 0.5}}
    config = {"img_size": (16, 16, 16), "spacing": (0.4, 0.4, 0.4), "slice_fwhm": 1.6}
    x = torch.zeros(1, 1, 16, 16, 16)
    image = Simulator({"type": "sr-ct", **config}, None, noise, 1)
    fourier = Simulator({"type": "sr-ct-fourier", **config}, None, noise, 1)
    y = image(x, [7])["y"]
    assert 20 < y.std() < 40
    assert torch.allclose(fourier.physics.encode(y), fourier(x, [7])["y"], atol=1e-3)


@pytest.mark.slow
def test_pretrained_starts_keep_the_hu_window(tmp_path):
    """Fine-tuning inherits the parent's normalisation; here the recipe's must win."""
    parent = tmp_path / "parent"
    net = build_model("reconresnet", res_blocks=1, starting_nfeatures=4)
    save_weight(parent, net.state_dict(), {"arch": "reconresnet", "norm": "legacy", "arch_args": {
        "res_blocks": 1, "starting_nfeatures": 4, "out_act": "sigmoid", "is3D": False}},
        WeightCard("reconresnet/mri", "reconresnet", Setting(modality="mri", task="recon", dim="2d")))
    common = ["--output", str(tmp_path / "b"), "--method", "norm", *QUICK, *tiny_phantoms(2), "--trainer.max_epochs=1"]
    pcct_parents, pcct.PARENTS = pcct.PARENTS, {k: (str(parent), v[1]) for k, v in pcct.PARENTS.items()}
    try:
        cli.main(["pcct", "adapt", "--models", "pcct-reconresnet", "pcct-reconresnet-slicewise", *common])
    finally:
        pcct.PARENTS = pcct_parents
    for name, arch in (("pcct-reconresnet", "reconresnet"), ("pcct-reconresnet-slicewise", "reconresnet-slicewise")):
        engine, card = load_engine(tmp_path / "b" / f"{name}-norm")
        assert (engine.hparams.norm, list(engine.hparams.window)) == ("window", [-1024, 3071])
        assert engine.hparams.arch == arch and engine.hparams.arch_args["out_act"] is None
        assert card.method == "norm" and card.parent.startswith(arch.split("/")[0])
        assert super_resolve(engine, io.Volume(torch.zeros(4, 16, 16), np.diag([0.4, 0.4, 1.6, 1]), (1.6, 0.4, 0.4))).data.shape[0] == 16


class GradientStep(torch.nn.Module):
    def forward(self, x0, y, physics):
        return x0 + physics.backproject(y - physics.A(x0))


@pytest.mark.slow
def test_compare_on_held_back_patients(tmp_path, monkeypatch):
    rows = []
    for i in range(8):
        hu = Phantom((24, 24, 24), length=1, seed=i, n_ellipses=20, window=(-1000, 1000))[0]["x"][0]
        write_series(tmp_path / "data" / f"ser-{i}", hu.numpy(), 0.4, patient=f"P{i}")
        rows.append({"series": f"ser-{i}", "patient": f"P{i}", "scanner": "AB"[i % 2], "split": "test"})
    for split in ("train", "val"):
        write_series(tmp_path / "data" / f"{split}-0", hu.numpy(), 0.4, patient=split)
        rows.append({"series": f"{split}-0", "patient": split, "scanner": "A", "split": split})
    (tmp_path / "cohort").mkdir()
    pd.DataFrame(rows).to_csv(tmp_path / "cohort" / "assignment.csv", index=False)
    splits = {s: pd.Series([r["series"] for r in rows if r["split"] == s]) for s in ("train", "val", "test")}
    pd.DataFrame(splits).to_csv(tmp_path / "cohort" / "splits.csv", index=False)
    cli.main(["pcct", "zero-shot", "--models", "pcct-interpolation", "--output", str(tmp_path / "a")])
    (tmp_path / "block.yaml").write_text("physics: {img_size: [16, 16, 16]}")
    weights = [str(tmp_path / "a" / f"pcct-interpolation-{m}") for m in ("linear", "cubic")]
    cli.main(["pcct", "scratch", "--models", "pcct-pd-unet", "--output", str(tmp_path / "c"), *QUICK,
              "--data", str(tmp_path / "data" / "*"), "--cohort", str(tmp_path / "cohort"), "--trainer.max_epochs=1",
              "--degradation", str(tmp_path / "block.yaml"), f"--model.arch_args={json.dumps(PD)}"])
    weights.append(str(tmp_path / "c" / "pcct-pd-unet"))
    assert load_engine(weights[-1])[1].data.startswith("patches(root=*, split_csv=splits.csv, units=hu, patch_size=[16, 16, 16]")
    # a network fresh from its initialisation hardly uses its operator; one gradient step does
    monkeypatch.setitem(_ARCHS, "gradient-step", Arch("gradient-step", GradientStep, Capability(needs_physics=True)))
    config = json.loads((tmp_path / "a" / "pcct-interpolation-linear" / "config.json").read_text())
    weights.append(str(tmp_path / "step"))
    save_weight(weights[-1], {}, {**config, "arch": "gradient-step", "arch_args": {}},
                WeightCard("gradient-step/test", "gradient-step", Setting()))
    shared = ["--weights", *weights, "--data", str(tmp_path / "data" / "*"), "--cohort", str(tmp_path / "cohort"), "--by", "scanner",
              "--device", "cpu"]
    tables = {}
    for width in (1.0, 1.5):
        cli.main(["pcct", "test", *shared, "--assumed-width", str(width), "--output", str(tmp_path / f"t{width}")])
        table = pd.read_csv(tmp_path / f"t{width}" / "per_series.csv")
        tables[width] = table.set_index(["weight", "subject"]).rmse
    assert len(table) == 4 * 8 and np.isfinite(table.rmse).all()
    changed = (tables[1.5] - tables[1.0]).abs()
    assert changed.filter(like="interpolation/").max() == 0  # does not use the slice profile
    assert changed["gradient-step/test"].min() > 1e-3  # HU; does, far above the rounding of 1e-6
    comparison = pd.read_csv(tmp_path / "t1.0" / "comparison.csv")
    assert set(comparison.n_subjects) == {8} and len(comparison.weight.unique()) == 3
    summary = pd.read_csv(tmp_path / "t1.0" / "summary.csv")
    assert set(summary[summary.by == "scanner"].n_subjects) == {4}
    settings = json.loads((tmp_path / "t1.5" / "settings.json").read_text())
    assert settings["assumed_width"] == 1.5 and settings["simulated_physics"]["slice_fwhm"] == 1.6


def test_calibration_block_reaches_every_model(tmp_path):
    block = {"physics": {"type": "sr-ct", "spacing": [0.4, 0.5, 0.5], "slice_profile": "box", "slice_fwhm": 2.4,
                         "slice_increment": 2.0, "blur": {"fwhm": 1.1}, "factor": [1.0, 1.0]},
             "noise": {"type": "ct-image", "sigma": 33.0, "pixel_mm": [0.5, 0.5], "nps": [[0, 0.5, 1], [0, 2, 1]]}}
    (tmp_path / "block.yaml").write_text(yaml.safe_dump(block))
    for name in ("pcct-rrdb", "pcct-fourier-pdunet"):
        args = SimpleNamespace(degradation=tmp_path / "block.yaml", data=None, cohort=None, overrides=[])
        engine = Engine([f"--config={RECIPES[name].path}", *pcct._overrides(args, name)], tmp_path / name)
        model = engine.engage(run=False).model
        physics = model.hparams.physics
        assert {k: physics[k] for k in block["physics"] if k != "type"} == {k: v for k, v in block["physics"].items() if k != "type"}
        assert physics["type"] == ("sr-ct-fourier" if "fourier" in name else "sr-ct") and model.hparams.noise["sigma"] == 33


@pytest.mark.slow
def test_calibrate_command_to_recipe(tmp_path):
    """Two DICOM series -> `calibrate` -> the file that `scratch --degradation` takes."""
    truth = Phantom((40, 40, 40), length=1, n_ellipses=30, window=(-1000, 800))[0]["x"][None]
    physics = {"type": "sr-ct", "img_size": (40, 40, 40), "spacing": 0.4, "slice_fwhm": 2.2, "slice_increment": 1.6,
               "slice_profile": "box", "blur": {"fwhm": 1.0}}
    low = Simulator(physics, fine=2).measure(truth)
    low = ct_image_noise(low, None, torch.Generator().manual_seed(0), 5.0, 0.4, {"peak": 0.5})
    write_series(tmp_path / "thin", truth[0, 0].numpy(), 0.4)
    uid = write_series(tmp_path / "thick", low[0, 0].numpy(), 1.6)
    offset = NORMAL * 0.6  # the first thick slice is centred 1.5 thin slices further
    for file in (tmp_path / "thick").iterdir():
        ds = pydicom.dcmread(file)
        assert ds.SeriesInstanceUID == uid
        ds.ImagePositionPatient = [round(float(a + b), 6) for a, b in zip(ds.ImagePositionPatient, offset)]
        ds.save_as(file)
    block = tmp_path / "block.yaml"
    cli.main(["pcct", "calibrate", "--high", str(tmp_path / "thin"), "--low", str(tmp_path / "thick"), "--noise-roi", "2", "8",
              "0", "4", "0", "4", "--output", str(block)])
    args = SimpleNamespace(degradation=block, data=None, cohort=None, overrides=[])
    model = Engine([f"--config={RECIPES['pcct-rrdb'].path}", *pcct._overrides(args, "pcct-rrdb")]).engage(run=False).model
    fitted = model.hparams.physics
    assert fitted["slice_fwhm"] == pytest.approx(2.2, rel=0.1) and fitted["blur"]["fwhm"] == pytest.approx(1.0, rel=0.1)
    assert fitted["slice_increment"] == pytest.approx(1.6, rel=1e-3) and model.physics.lr_size == (16, 64, 64)
    assert model.hparams.noise["type"] == "ct-image" and 2 < model.hparams.noise["sigma"] < 8


def test_chain_of_stage_d_is_valid():
    init, plan = plan_chain(pcct.Path(pcct.__file__).with_name("pcct-chain.yaml"))
    assert init is None and [name for name, _ in plan] == ["01-train", "02-finetune"]
