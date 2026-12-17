"""`patternenhancer`: the single entry point; the GUI and the job launchers only build these commands."""
import argparse
import importlib
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import yaml

COMMANDS = {}
# modules that register further commands; they keep their heavy imports inside the functions
MODULES = ("TenForward.evaluate", "TenForward.complexity", "Bridge.finetune", "Bridge.weights_command",
           "Engineering.simulate.command", "Shuttlebay.launch", "Viewscreen.command", "TenForward.explain",
           "Engineering.datasets.cohort", "executors.SuperRes.pcct")


def command(name, help):
    """Register `function(args)`; `function.arguments(parser)` adds its options."""
    def wrap(function):
        COMMANDS[name] = (help, function)
        return function

    return wrap


def add_setting_arguments(parser):
    from patternenhancer.Bridge.Registry.setting import AXES, PATTERNS

    meaning = {"modality": "kind of scanner", "task": "what the model does", "dim": "dimensions; +t: a time series",
               "sampling": "how the raw data are sampled; image: the measurement is itself an image", "domain": "where the network works",
               "dtype": "number type of the network", "coils": "receive coils of the data", "pattern": "undersampling or degradation"}
    for axis, values in {**AXES, "pattern": PATTERNS}.items():
        parser.add_argument(f"--{axis}", choices=values, help=meaning[axis])
    parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                        help="setting parameter, for example spokes=30 (repeatable)")


def setting_from(args):
    from patternenhancer.Bridge.Registry.setting import AXES, Setting

    params = {k: yaml.safe_load(v) for k, v in (p.split("=", 1) for p in args.param)}
    return Setting(**{a: getattr(args, a) for a in (*AXES, "pattern")}, params=params)


@command("list", "weights, recipes and architectures for a setting")
def list_(args):
    from patternenhancer.Bridge.Registry import query

    answer = query(setting_from(args))
    print("Ready weights (run `infer`):")
    for card in answer.ready:
        print(f"  {card.id}  [{card.licence or 'no licence stated'}]")
    print("Fine-tunable weights, nearest setting first (run `finetune`):")
    for distance, card in answer.finetunable:
        print(f"  {card.id}  (distance {distance:g})")
    print("Recipes (run `train`):")
    for recipe in answer.recipes:
        print(f"  {recipe.name}  [{recipe.status}]")
    print("Possible, untested architectures:")
    for arch in answer.possible:
        print(f"  {arch.name}")


list_.arguments = add_setting_arguments


@command("lineage", "the weights a weight descends from")
def lineage_(args):
    from patternenhancer.Bridge.Registry import lineage

    for card in lineage(args.weight):
        print(f"{card.id}  [{card.method or 'unknown method'}]  {card.data}")


lineage_.arguments = lambda p: p.add_argument("weight", help="weight id or folder")


@command("train", "train from scratch with a recipe")
def train(args):
    from patternenhancer.Bridge.MainEngine import Engine

    Engine([f"--config={recipe_path(args.config)}", *args.overrides], output=args.output).engage()


def _train_arguments(p):
    p.add_argument("--config", required=True, help="recipe name or YAML file")
    p.add_argument("--output", required=True,
                   help="folder of the new weight; the same command continues an interrupted run")
    p.epilog = "Any other option goes to LightningCLI, for example --trainer.max_epochs=1 or --print_config."
    p.set_defaults(overrides=[])


train.arguments = _train_arguments


def recipe_path(name):
    from patternenhancer.Bridge.Registry import recipes

    if Path(name).is_file():
        return name
    if name not in (known := recipes()):
        raise SystemExit(f"no recipe {name!r}; known: {', '.join(known)}")
    return known[name].path


def read_recipe(path):
    """The recipe with what it takes from its `base`."""
    config = yaml.safe_load(Path(path).read_text())
    if not (base := (config.get("recipe") or {}).get("base")):
        return config
    base = read_recipe(Path(path).parent / base)
    return {**base, **config, "model": {**base["model"], **config.get("model", {})}, "data": {**base["data"], **config.get("data", {})}}


@command("infer", "run a weight on new data")
def infer(args):
    import torch

    import patternenhancer
    from patternenhancer.Bridge.AuxiliaryEngines.Uncertainty import Uncertain
    from patternenhancer.Bridge.Registry import load_engine
    from patternenhancer.Engineering.datasets import io

    engine, card = load_engine(args.weight)
    wanted = setting_from(args)
    mismatch = not card.setting.matches(wanted)
    if mismatch and not args.force:
        raise SystemExit(f"{card.id} was trained for {card.setting.to_dict()}, not for {wanted.to_dict()}. "
                         "Use `finetune` to adapt it, or --force to run it anyway.")
    if args.dc:
        engine.hparams.dc = args.dc
    engine.to(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.prior and len(args.input) > 1:
        raise SystemExit("--prior belongs to one input: run the others by themselves")
    targets = {}
    for path in args.input:  # everything that can be refused is refused before hours of computing
        volume = io.read(path)
        if args.dc and not _uses_measurements(engine, card, volume):
            raise SystemExit(f"--dc needs raw data that this weight can use, and {path} has none")
        if args.prior and _uses_measurements(engine, card, volume):
            raise SystemExit(f"{card.id} reconstructs {path} from its own measurements, where --prior has no place: give the initial "
                             "image as NIfTI with --prior, or leave --prior out")
        target = _destination(volume, Path(args.output))
        written = [target, *([_spread_path(target)] if args.uncertainty else [])]
        if target in targets:
            raise SystemExit(f"{targets[target]} and {path} would both be written to {target}: run them with different --output")
        if taken := [p for p in written if p.is_file() or p.is_dir() and any(p.iterdir())]:
            raise SystemExit(f"{taken[0]} exists, and nothing is overwritten")
        targets[target] = path
    for path in args.input:
        runner = Uncertain(engine, args.uncertainty, args.samples) if args.uncertainty else engine
        volume = volume if len(args.input) == 1 else io.read(path)
        result = _reconstruct(runner, card, volume, args)
        result.meta["derivation"] = f"{card.id}, SHA-256 {card.sha256[:12]}"
        options = {"deidentify": args.deidentify} if result.format == "dicom" else {}
        written = io.write(result, _destination(volume, Path(args.output)), **options)
        provenance = {"patternenhancer": patternenhancer.__version__, "weight": card.id, "weight_sha256": card.sha256, "weight_licence": card.licence,
                      "trained_setting": card.setting.to_dict(), "requested_setting": wanted.to_dict(),
                      "setting_mismatch_forced": mismatch,
                      "data_consistency": engine.hparams.dc if _uses_measurements(engine, card, volume) else None,
                      "use": "research use only"}
        if args.uncertainty:
            provenance["uncertainty"] = {"method": args.uncertainty, "samples": runner.runs}
            spread = _reconstruct(runner.replay(), card, volume, args)
            spread.format, spread.source = "nifti", None
            print(io.write(spread, _spread_path(written)))
        Path(f"{written}.json").write_text(json.dumps(provenance, indent=2) + "\n")
        print(written)


SUFFIX = {"npy": ".npy", "mat": ".mat"}  # raw formats are read only and our samples are no images: those give NIfTI


def _destination(volume, output):
    """The path `infer` writes for this input: `output` if it names a file of the right format, else a file in that folder."""
    if volume.format == "dicom":  # one series per folder: the second input would find IM00001.dcm taken
        return output / volume.meta["series_uid"]
    suffix = SUFFIX.get(volume.format, ".nii.gz")
    named = output.name.endswith((".nii", ".nii.gz") if suffix == ".nii.gz" else suffix)
    return output if named else output / f"{volume.meta['subject']}{suffix}"


def _spread_path(written):
    name = re.sub(r"\.(nii\.gz|nii|npy|mat)$", "", written.name)
    return written.with_name(f"{name}_std.nii.gz")


def _coils(card, volume):
    """Coils of the raw data of a file, 0 without raw data. A 3D sample is (coils, ...), 2D data are (slices, coils, ...)."""
    return volume.extra["y"].shape[0 if card.setting.dim == "3d" else 1] if "y" in volume.extra else 0


def _refines(engine, card, volume):
    return (engine.hparams.physics or {}).get("type", "").startswith("sr-ct") and card.setting.dim == "3d" and "y" not in volume.extra


def _uses_measurements(engine, card, volume):
    coils = _coils(card, volume)
    return _refines(engine, card, volume) or bool(coils) and engine.physics is not None and (
        coils == 1 or "coil_maps" in engine.physics.batch_params)


def _reconstruct(engine, card, volume, args):
    """The route that fits the weight and the file: raw data, a low-resolution scan, slices or a volume."""
    import torch

    from patternenhancer.Bridge.AuxiliaryEngines import Inference as run
    from patternenhancer.Engineering.datasets import io
    from patternenhancer.Engineering.datasets.volumes import crop_or_pad
    from patternenhancer.Engineering.physics.ct import mu2hu

    def to_hu(x):
        if volume.meta.get("units") != "1/mm":
            return x
        spread = getattr(engine, "replaying", None) is not None  # a standard deviation has no offset
        return mu2hu(x) - (mu2hu(torch.zeros(())) if spread else 0)

    if args.size:
        volume = run.resize_volume(volume, args.size)
    if _refines(engine, card, volume):
        return run.super_resolve(engine, volume, args.patch, args.overlap)
    if "y" in volume.extra and str(volume.meta.get("dim")).endswith("+t"):
        raise SystemExit(f"{volume.meta.get('subject')}: simulated dynamic samples (.h5, {volume.meta['dim']}) are for checks only; "
                         "give `infer` the low-resolution series as a 4D NIfTI file, with --prior for a weight that needs one")
    own, scale = "x0" in volume.extra, float(volume.meta.get("x_max", 1.0))  # `simulate` divided by x_max
    raw = volume
    if volume.format not in ("nifti", "npy", "mat", "dicom"):
        volume = replace(volume, format="nifti", source=None, extra={})
    if _uses_measurements(engine, card, raw):
        out = run.reconstruct_measurements(engine, raw)
        if raw.format == "fastmri":  # k-space is larger than the image of the scanner
            out = crop_or_pad(out, raw.data.shape[-2:])
        return volume.with_data(to_hu(out * scale))
    if engine.needs_physics:
        raise SystemExit(f"{card.id} needs measurements (k-space or sinograms) that fit it; this file has "
                         + (f"raw data of {_coils(card, raw)} coils" if "y" in raw.extra else "only an image"))
    if own:  # `data` of our own samples is the ground truth: the network gets the initial image
        x0 = raw.extra["x0"]
        volume = volume.with_data(to_hu((x0[:, 0] if raw.meta.get("slices_first") else x0[0]) * scale))
    elif "y" in raw.extra:
        print(f"warning: {card.id} cannot use these raw data ({_coils(card, raw)} coils): it gets the coil-combined image of the file",
              file=sys.stderr)
    static = io.read(args.prior).data if args.prior else None
    if volume.data.ndim == 4:
        return volume.with_data(run.reconstruct_dynamic(engine, volume.data, static, args.patch or volume.data.shape[1:],
                                                        args.overlap))
    if static is not None:
        if static.shape != volume.data.shape:
            raise SystemExit(f"--prior has the grid {tuple(static.shape)}, the input {tuple(volume.data.shape)}")
        if engine.norm.mode != "window":  # HU are absolute; MR images are each relative to their own maximum, as in training
            static = static * (volume.data.abs().max() / static.abs().max())
    if card.setting.dim == "2d":
        return volume.with_data(run.reconstruct_slices(engine, volume.data, prior=static))
    return volume.with_data(run.reconstruct_patches(engine, volume.data, args.patch or volume.data.shape, args.overlap, static))


def _infer_arguments(p):
    p.add_argument("--weight", required=True, help="weight id or folder")
    p.add_argument("--input", required=True, nargs="+", help="NIfTI, DICOM folder, NPY, MAT, HDF5, fastMRI or ISMRMRD")
    p.add_argument("--output", required=True, help="folder, or file when there is one input")
    p.add_argument("--device", help="cuda, cuda:1 or cpu; default: the GPU if there is one")
    p.add_argument("--size", type=int, nargs=3, help="first interpolate the input to this grid (D H W), for 3D "
                                                     "super-resolution weights that refine an interpolated image")
    p.add_argument("--prior", help="for weights with a second input: the other contrast on the grid of the input, or the static scan of a "
                   "dynamic series (4D input)")
    p.add_argument("--patch", type=int, nargs=3, help="3D patch size (D H W); default: the whole volume")
    p.add_argument("--overlap", type=float, default=0.5, help="share of a patch that overlaps the next one, 0 to 1")
    p.add_argument("--dc", choices=("hard", "soft"), help="data consistency after the network; needs raw data")
    p.add_argument("--uncertainty", choices=("mc-dropout", "weight-noise", "tta"),
                   help="also write the voxel-wise standard deviation over --samples runs; the output is their mean")
    p.add_argument("--samples", type=int, default=8, help="runs for --uncertainty")
    p.add_argument("--deidentify", action="store_true", help="DICOM output: empty direct identifiers (a subset of the basic "
                   "profile; see docs/patient-data.md)")
    p.add_argument("--force", action="store_true", help="run although the setting does not match the weight")
    add_setting_arguments(p)


infer.arguments = _infer_arguments


def build_parser():
    for module in MODULES:
        importlib.import_module(f"patternenhancer.{module}")
    parser = argparse.ArgumentParser(prog="patternenhancer", description="Research use only. Not a medical device.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (text, function) in COMMANDS.items():
        p = sub.add_parser(name, help=text, description=text)
        getattr(function, "arguments", lambda p: None)(p)
    return parser


def main(argv=None):
    parser = build_parser()
    args, rest = parser.parse_known_args(argv)
    if hasattr(args, "overrides"):
        args.overrides = rest
    elif rest:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    COMMANDS[args.command][1](args)


if __name__ == "__main__":
    from patternenhancer.Bridge.cli import main  # the registered commands live in the imported module, not in __main__

    sys.exit(main())
