"""`patternenhancer pcct`: the stages of the photon-counting CT super-resolution study, on one recipe per model.

    calibrate   degradation of the target scanner from a registered pair of scans, as a block for --degradation
    zero-shot   stage A: interpolation, DRUNet plug-and-play and RAM, stored as weight folders like any trained model
    adapt       stage B: start from existing weights, one run per model and fine-tuning method
    scratch     stage C: the same architectures from scratch
    test        simulate, super-resolve and compare on the held-back patients; also with a wrong slice profile

Stage D (public CT, then the site's data) is a chain: `patternenhancer chain --config executors/SuperRes/pcct-chain.yaml`.
"""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import yaml

from patternenhancer.Bridge.cli import command, recipe_path

BASE = "pcct-unet3d"
MODES = ("linear", "cubic", "lanczos", "sinc")
ZERO_SHOT = ("pcct-interpolation", "pcct-drunet-pnp", "pcct-ram")
SCRATCH = ("pcct-unet3d", "pcct-unet-mss", "pcct-rrdb", "pcct-shuffleunet", "pcct-reconresnet", "pcct-reconresnet-slicewise",
           "pcct-pd-net", "pcct-pd-unet", "pcct-fourier-pdnet", "pcct-fourier-pdunet")
# Linear head and a residual connection instead of the sigmoid, so the last layer has to be learnt again.
_LINEAR = {"arch_args": {"out_act": None, "forwardV": 1}, "reinit": ["finalconv"]}
_IXI = "reconresnet/mri-recon-2d-varden1d30-ixit1hhguys-bet"
# recipe: (parent weight, adapt block); none of them has seen CT
PARENTS = {
    "pcct-unet3d": ("unet3d/mri-sr-3d-centre6p25-chaos", {}),
    "pcct-reconresnet": (_IXI, {**_LINEAR, "arch_args": {**_LINEAR["arch_args"], "is3D": True}, "inflate": "centre"}),
    "pcct-reconresnet-slicewise": (_IXI, _LINEAR),
}


def _read(path):
    return yaml.safe_load(Path(path).read_text())


def _overrides(args, recipe):
    """LightningCLI options of the site: data and degradation, the same for every model."""
    out, base = [], _read(recipe_path(BASE))["model"]
    physics = dict(base["physics"])
    if args.degradation:
        block = _read(args.degradation)
        new = {k: v for k, v in block["physics"].items() if k != "type"}  # the Fourier recipes keep their operator
        if not isinstance(new.get("slice_profile", ""), str):
            new.setdefault("slice_fwhm", None)
        physics |= new
        out += [f"--model.physics.{k}={v if isinstance(v, str) else json.dumps(v)}" for k, v in new.items()]
        if "noise" in block:
            out.append(f"--model.noise={json.dumps(block['noise'])}")
            if "noise_hu" in (_read(recipe_path(recipe))["model"].get("arch_args") or {}):
                out.append(f"--model.arch_args.noise_hu={block['noise']['sigma']}")
        head = _read(recipe_path(recipe))["recipe"]
        params = {k: physics[k] for k in ("slice_fwhm", "slice_increment") if physics.get(k)}
        out.append(f"--recipe={json.dumps({**head, 'setting': {**head['setting'], 'params': params}})}")
    given = [a.removeprefix("--model.physics.").split("=", 1) for a in args.overrides if a.startswith("--model.physics.") and "=" in a]
    physics |= {k: yaml.safe_load(v) for k, v in given}  # they come last in the command, so they win there too
    if args.data:
        from patternenhancer.Engineering.datasets.io import read
        from patternenhancer.Engineering.datasets.volumes import list_files

        split = str(Path(args.cohort) / "splits.csv") if args.cohort else None
        if split is None:
            raise SystemExit("--data needs --cohort, the output of `patternenhancer cohort split`: patients must not be in two splits")
        common = {"type": "patches", "root": args.data, "split_csv": split, "units": "hu", "patch_size": physics["img_size"]}
        _check_spacing(read(list_files(args.data, split, "train")[0]), physics)
        out += [f"--data.train={json.dumps({**common, 'split': 'train', 'per_volume': 16})}",
                f"--data.val={json.dumps({**common, 'split': 'val', 'per_volume': 8, 'fixed': True})}"]
    return out + args.overrides


def _check_spacing(volume, physics):
    """The operator works in mm: high-resolution data of another slice distance would be degraded wrongly, without an error."""
    import numpy as np

    expected = float(np.broadcast_to(physics["spacing"], 3)[0])
    if abs(volume.spacing[0] / expected - 1) > 0.05:
        raise SystemExit(f"the high-resolution slices are {volume.spacing[0]:.4g} mm apart, the recipe says {expected:.4g} mm: "
                         "calibrate on these data, or give --model.physics.spacing")


def _finished(folder):
    if (folder / "model.safetensors").exists():
        print(f"{folder.name}: finished before, skipped")
        return True
    return False


def zero_shot(args):
    """Nothing is trained: the published weights and the settings become a weight folder, for `test` and `infer`."""
    from patternenhancer.Bridge.MainEngine import Engine
    from patternenhancer.Bridge.WarpDrives.DeepInverse._common import WEIGHTS

    for recipe in args.models or ZERO_SHOT:
        modes = MODES if recipe == "pcct-interpolation" else (None,)
        for mode in modes:
            folder = Path(args.output) / (f"{recipe}-{mode}" if mode else recipe)
            if _finished(folder):
                continue
            extra = [f"--model.arch_args.mode={mode}"] if mode else []
            engine = Engine([f"--config={recipe_path(recipe)}", *_overrides(args, recipe), *extra], folder)
            cli = engine.engage(run=False)
            card = engine._card(cli, None)
            card.method, card.data = "zero-shot", ""
            arch_args = dict(cli.model.hparams.arch_args)
            if "pretrained" in arch_args:
                source = arch_args["pretrained"]
                card.source = f"https://huggingface.co/{WEIGHTS[card.arch.split('-')[0]][0]}" if source is True else "local file"
                card.licence = "BSD-3-Clause" if source is True else "unknown"
                card.notes = "" if source is True else "Licence of the weights unknown: check before bundling them."
                cli.model.hparams.arch_args = {**arch_args, "pretrained": None}  # they are in the folder now
            engine._export(cli.model, SimpleNamespace(monitor=None), card)


def _as_slicewise(weight, folder):
    """The 2D weight under the architecture that applies it to the slices of a volume. Fine-tuning keeps the architecture of
    its parent, so the parent has to have it."""
    from patternenhancer.Bridge.Registry import WeightCard, load_engine, save_weight

    if not (folder / "model.safetensors").exists():
        engine, card = load_engine(weight)
        config = json.loads((Path(card.path) / "config.json").read_text())
        arch_args = {k: v for k, v in config["arch_args"].items() if k != "is3D"}
        save_weight(folder, engine.net.state_dict(), {**config, "arch": "reconresnet-slicewise", "arch_args": arch_args},
                    WeightCard(**{**vars(card), "id": f"reconresnet-slicewise/{card.id.split('/')[1]}", "method": "converted",
                                  "arch": "reconresnet-slicewise", "parent": f"{card.id}@{card.sha256[:12]}"}))
    return folder


def adapt(args):
    from patternenhancer.Bridge.MainEngine import Engine

    if args.parent and len(args.models or ()) != 1:
        raise SystemExit("--parent needs exactly one --models")
    base = _read(recipe_path(BASE))["model"]
    window = [f"--model.norm={base['norm']}", f"--model.window={json.dumps(base['window'])}"]  # not those of the MRI parents
    for recipe in args.models or PARENTS:
        if not args.parent and recipe not in PARENTS:
            raise SystemExit(f"no pretrained weight is known for {recipe}: give one with --parent")
        parent, change = (args.parent, _read(args.adapt) if args.adapt else {}) if args.parent else PARENTS[recipe]
        if recipe == "pcct-reconresnet-slicewise" and not args.parent:
            parent = _as_slicewise(parent, Path(args.output) / "converted-parent")
        for method in args.method:
            folder = Path(args.output) / f"{recipe}-{method}"
            if _finished(folder):
                continue
            how = {"type": method} | ({"rank": args.rank} if args.rank and method in ("lora", "dora") else {})
            Engine([f"--config={recipe_path(recipe)}", *window, *_overrides(args, recipe)], folder, parent, how,
                   change).engage()


def scratch(args):
    from patternenhancer.Bridge.MainEngine import Engine

    for recipe in args.models or SCRATCH:
        folder = Path(args.output) / recipe
        if not _finished(folder):
            Engine([f"--config={recipe_path(recipe)}", *_overrides(args, recipe)], folder).engage()


def calibrate(args):
    from patternenhancer.Engineering.datasets.io import read
    from patternenhancer.Engineering.physics.calibration import calibrate_pair

    r = args.noise_roi
    block, report = calibrate_pair(read(args.high), read(args.low), r and ((r[0], r[1]), (r[2], r[3]), (r[4], r[5])))
    Path(args.output).write_text(f"# patternenhancer pcct calibrate; quality of the fit: {json.dumps(report)}\n"
                                 + yaml.safe_dump(block, sort_keys=False, default_flow_style=None))
    print(json.dumps(report, indent=2))
    if report["at_bound"]:
        print("WARNING: a width is at the limit of its range: the pair does not determine it, do not use this block")


def wrong_profile(physics, scale):
    """The degradation as a model would believe it to be, with a slice profile `scale` times as wide. Same slice positions."""
    if isinstance(physics.get("slice_profile", "box"), str):
        fwhm = physics.get("slice_fwhm") or physics["slice_increment"]
        return {**physics, "slice_fwhm": fwhm * scale, "slice_increment": physics.get("slice_increment") or fwhm}
    offsets, sensitivities = physics["slice_profile"]
    return {**physics, "slice_profile": [[z * scale for z in offsets], sensitivities]}


def simulate_pair(volume, physics, noise, fine, seed):
    """(truth, low-resolution Volume) of a sharp Volume, cropped so that the low-resolution slices fill it exactly.

    shortcut: the whole volume at once on a grid `fine` times finer, on the CPU: about 10 GB for 512 x 512 x 300 voxels.
    """
    from dataclasses import replace

    from patternenhancer.Bridge.AuxiliaryEngines.Inference import _ratio
    from patternenhancer.Engineering.physics import build_physics
    from patternenhancer.Engineering.simulate import Simulator

    _check_spacing(volume, physics)
    config = {k: v for k, v in physics.items() if k != "pad"} | {"type": "sr-ct"}
    steps = [step for step, _ in build_physics(config).geometry]
    size = [n // _ratio(step)[0] * _ratio(step)[0] for n, step in zip(volume.data.shape, steps)]
    if not all(size):
        raise ValueError(f"a volume of {tuple(volume.data.shape)} voxels is shorter than one low-resolution voxel")
    truth = volume.data[tuple(map(slice, size))].float()
    spacing = [config["spacing"][0] if isinstance(config["spacing"], list) else config["spacing"], *volume.spacing[1:]]
    simulator = Simulator({**config, "img_size": size, "spacing": [float(s) for s in spacing]}, None, noise, fine)
    low = simulator(truth[None, None], [seed])["y"][0, 0]
    return truth, replace(volume, data=low, affine=simulator.physics.lr_affine(volume.affine),
                          spacing=tuple(s * step for s, step in zip(volume.spacing, steps)))


def test(args):
    import zlib

    import numpy as np
    import pandas as pd
    import torch

    from patternenhancer.Bridge.AuxiliaryEngines.Inference import super_resolve
    from patternenhancer.Bridge.Registry import load_engine
    from patternenhancer.Engineering.datasets.io import read
    from patternenhancer.Engineering.datasets.volumes import list_files, stem
    from patternenhancer.TenForward import evaluate

    output = Path(args.output)
    by = [c for c in args.by.split(",") if c]
    cohort = pd.read_csv(Path(args.cohort) / "assignment.csv", dtype=str)
    files = list_files(args.data, Path(args.cohort) / "splits.csv", args.split)
    groups = cohort.assign(subject=[stem(s) for s in cohort["series"]])[list(dict.fromkeys(["subject", "patient", *by]))]
    if missing := sorted({stem(f) for f in files} - set(groups["subject"])):
        raise SystemExit(f"series without a row in {args.cohort}/assignment.csv: {', '.join(missing)}")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    for weight in args.weights:
        engine, card = load_engine(weight)
        if card.id in models:
            raise SystemExit(f"two weights are called {card.id}")
        models[card.id] = engine
    # every model is tested on the same simulated scans: those of --degradation, or of the first weight
    reference = next(iter(models.values())).hparams
    truth_block = _read(args.degradation) if args.degradation else {}
    physics = {**reference.physics, **truth_block.get("physics", {}), "img_size": reference.physics["img_size"]}
    noise = truth_block.get("noise", reference.noise)

    rows, costs = [], {name: [] for name in models}
    for file in files:
        truth, low = simulate_pair(read(file), physics, noise, reference.fine, zlib.crc32(file.name.encode()))
        for name, engine in models.items():
            believed = engine.hparams.physics
            if args.assumed_width != 1:
                engine.hparams.physics = wrong_profile(believed, args.assumed_width)
            engine.to(device)
            start = time.perf_counter()
            out = super_resolve(engine, low, args.patch, args.overlap)
            costs[name].append(time.perf_counter() - start)
            engine.to("cpu")
            engine.hparams.physics = believed
            if out.data.shape != truth.shape:
                raise ValueError(f"{name}: output {tuple(out.data.shape)}, truth {tuple(truth.shape)}; another voxel ratio?")
            rows.append({"weight": name, "subject": stem(file), "bias": float((out.data - truth).mean()),
                         **evaluate.subject_metrics(out.data, truth, args.data_range)})
    metrics = [k for k in rows[0] if k not in ("weight", "subject")]
    frame = pd.DataFrame(rows).merge(groups, on="subject")
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "per_series.csv", index=False)

    def per_patient(name, columns=()):  # the patient is the unit of every summary and test, not the series
        part = frame[frame["weight"] == name]
        return part.groupby(["patient", *columns])[metrics].mean().reset_index().rename(columns={"patient": "subject"})

    summary, comparison, first = [], [], next(iter(models))
    for name in models:
        tables = [evaluate.summarise(per_patient(name), metrics)]
        tables += [t[t["by"] != "all"] for t in (evaluate.summarise(per_patient(name, [c]), metrics, [c]) for c in by)]
        summary.append(pd.concat(tables).assign(weight=name))
        if name != first and len(per_patient(name)) >= evaluate.MIN_SUBJECTS:
            comparison.append(evaluate.compare(per_patient(name), per_patient(first), metrics).assign(weight=name, against=first))
    pd.concat(summary).to_csv(output / "summary.csv", index=False)
    if comparison:
        table = pd.concat(comparison).drop(columns="p_holm")
        table["p_holm"] = evaluate.holm(table["p"])  # over all models and metrics
        table.to_csv(output / "comparison.csv", index=False)
    elif len(models) > 1:
        print(f"no paired tests: fewer than {evaluate.MIN_SUBJECTS} patients")
    pd.DataFrame([{"weight": n, "parameters": sum(p.numel() for p in e.net.parameters()), "seconds_per_volume": np.median(costs[n])}
                  for n, e in models.items()]).to_csv(output / "cost.csv", index=False)
    settings = {"split": args.split, "simulated_physics": physics, "noise": noise, "assumed_width": args.assumed_width,
                "definitions": evaluate.definitions(metrics, args.data_range), "device": str(device)}
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(pd.concat(summary).query("by == 'all'").pivot(index="weight", columns="metric", values="median").to_string())


ACTIONS = {"calibrate": calibrate, "zero-shot": zero_shot, "adapt": adapt, "scratch": scratch, "test": test}


@command("pcct", "super-resolution of photon-counting CT: calibrate, zero-shot, adapt, scratch, test")
def pcct(args):
    if args.overrides and args.action in ("calibrate", "test"):
        raise SystemExit(f"unrecognized arguments: {' '.join(args.overrides)}")
    ACTIONS[args.action](args)


def _arguments(p):
    p.set_defaults(overrides=[])
    actions = p.add_subparsers(dest="action", required=True)
    c = actions.add_parser("calibrate", help="degradation block from a registered pair of scans")
    c.add_argument("--high", required=True, help="thin, sharp series")
    c.add_argument("--low", required=True, help="thick series of the same scan, or a registered scan of the target scanner")
    c.add_argument("--noise-roi", type=int, nargs=6, metavar=("D0", "D1", "H0", "H1", "W0", "W1"),
                   help="homogeneous region in voxels of --low")
    c.add_argument("--output", required=True, help="YAML file for --degradation")
    for name, default, text in (("zero-shot", ZERO_SHOT, "stage A"), ("adapt", PARENTS, "stage B"), ("scratch", SCRATCH, "stage C")):
        s = actions.add_parser(name, help=text, epilog="Any other option goes to LightningCLI, the same for every model: "
                               "--trainer.max_epochs=5, --model.loss=mse, ...")
        s.add_argument("--models", nargs="+", metavar="RECIPE", help=f"default: {', '.join(default)}")
        s.add_argument("--data", help="glob of the thin, sharp series, for example '/data/audit/series/*'")
        s.add_argument("--cohort", help="output folder of `patternenhancer cohort split`")
        s.add_argument("--degradation", help="YAML file of `calibrate`")
        s.add_argument("--output", required=True, help="folder; one weight folder per model is made in it, finished ones are skipped")
        if name == "adapt":
            s.add_argument("--method", nargs="+", default=["norm", "lora", "full"], choices=("norm", "lora", "dora", "full"),
                           help="one weight is trained per method")
            s.add_argument("--rank", type=int, help="of lora and dora, default 8")
            s.add_argument("--parent", help="start from this weight instead")
            s.add_argument("--adapt", help="with --parent: YAML file {arch_args: ..., reinit: ..., inflate: ...}")
    t = actions.add_parser("test", help="compare weights on simulated scans of held-back patients")
    t.add_argument("--weights", nargs="+", required=True, help="the first one is what the others are tested against")
    t.add_argument("--data", required=True, help="glob of the thin, sharp series")
    t.add_argument("--cohort", required=True, help="output folder of `patternenhancer cohort split`")
    t.add_argument("--split", default="test", choices=("val", "test", "heldout"), help="which patients")
    t.add_argument("--by", default="scanner,contrast,anatomy,stent", help="columns for the subgroup table")
    t.add_argument("--degradation", help="simulate with this block instead of the degradation of the first weight")
    t.add_argument("--assumed-width", type=float, default=1.0, help="robustness test: the models believe in a slice profile this "
                   "many times as wide as the one the scans are simulated with")
    t.add_argument("--data-range", type=float, default=4095.0, help="HU, for SSIM and PSNR; fix it in the protocol")
    t.add_argument("--patch", type=int, nargs=3, help="3D patch size (D H W)")
    t.add_argument("--overlap", type=float, default=0.5, help="share of a patch that overlaps the next one, 0 to 1")
    t.add_argument("--device", help="cuda, cuda:1 or cpu; default: the GPU if there is one")
    t.add_argument("--output", required=True, help="new folder for the tables and figures")


pcct.arguments = _arguments
