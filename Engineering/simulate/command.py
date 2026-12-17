"""`patternenhancer simulate`: fully sampled or high-resolution data -> one checked HDF5 file per subject, and `manifest.json`."""
import hashlib
import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from patternenhancer import ROOT, __version__
from patternenhancer.Bridge.cli import command, read_recipe, recipe_path

PACKAGES = ("torch", "numpy", "scipy", "deepinv", "torchkbnufft", "astra-toolbox", "h5py", "nibabel", "pydicom")
SIMULATION = ("physics", "pattern", "noise", "fine", "legacy", "phase", "coils")  # arguments of Simulator under `model:`
CHUNK = 8  # slices simulated at once


def find_inputs(root):
    """A file; or in a folder every volume file and every folder that holds DICOM files (one series each)."""
    from pydicom.misc import is_dicom

    from patternenhancer.Engineering.datasets.volumes import SUFFIXES

    root = Path(root)
    if not root.is_dir():
        return [root]
    files = [p for p in root.rglob("*") if p.is_file()]
    volumes = {p for p in files if p.name.lower().endswith(SUFFIXES)}
    return sorted(volumes | {p.parent for p in files if p not in volumes and p.name != "DICOMDIR" and is_dicom(p)})


def hash_input(path):
    """SHA-256 of a file, or of the sorted list of names and hashes of a folder."""
    from patternenhancer.Bridge.Registry.cards import sha256

    if path.is_file():
        return sha256(path)
    lines = [f"{p.relative_to(path)} {sha256(p)}\n" for p in sorted(path.rglob("*")) if p.is_file()]
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def commit():
    """Commit of the source checkout, ending in -dirty if tracked files were changed; None without one."""
    if not (ROOT / ".git").exists():
        return None
    git = ["git", "-C", str(ROOT), "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    try:
        return subprocess.run(git, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def versions():
    found = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:  # the optional ones
            pass
    return found


def ground_truth(volume, modality, dim, projects):
    """(x as (B, 1, *spatial), {how it was scaled}): MRI in [0, 1], CT in 1/mm for projections and in HU otherwise."""
    from patternenhancer.Engineering.physics.ct import hu2mu

    time = dim.endswith("+t")
    if volume.data.ndim != 3 + time:
        raise SystemExit(f"{volume.meta['subject']}: shape {tuple(volume.data.shape)}, but the recipe is {dim}")
    data, units = volume.data, {"units": "HU"}
    if modality == "mri":
        peak = float(data.abs().max())
        if peak == 0:
            raise SystemExit(f"{volume.meta['subject']}: the volume is empty")
        data, units = data / peak, {"units": "volume maximum", "x_max": peak}
    elif projects:  # below -1000 HU there is only padding
        data, units = hu2mu(data).clamp(min=0), {"units": "1/mm"}
    if dim.startswith("3d"):
        return data[None, None], units
    return (data.transpose(0, 1) if time else data)[:, None], units


def run(simulator, x, seeds, device):
    """Simulate and check in chunks. Returns the sample on the CPU and {check: [lowest, highest]}."""
    import torch

    from .checks import run_checks

    parts, checks = [], {}
    keys = ("x", "x0") if simulator.physics is None else ("x", "y", "x0")  # motion has no measurements
    for chunk, chunk_seeds in zip(x.split(CHUNK), (seeds[i:i + CHUNK] for i in range(0, len(seeds), CHUNK))):
        out = simulator(chunk.to(device), chunk_seeds)
        if simulator.physics is None:  # motion: the corrupted image as a scanner shows it
            out = {**out, "x0": out["x0"].abs()}
        for name, value in (run_checks(simulator, out) if simulator.physics else {}).items():
            low, high = checks.get(name, (value, value))
            checks[name] = [min(low, value), max(high, value)]
        parts.append({**{k: out[k].cpu() for k in keys}, "params": {k: v.cpu() for k, v in out["params"].items()}})
    sample = {k: torch.cat([p[k] for p in parts]) for k in keys}
    sample["params"] = {k: torch.cat([p["params"][k] for p in parts]) for k in parts[0]["params"]}
    return sample, checks


@command("simulate", "make checked training pairs from fully sampled or high-resolution data")
def simulate(args):
    import torch

    from patternenhancer.Bridge.Registry.setting import Setting
    from patternenhancer.Engineering.datasets import io
    from patternenhancer.Engineering.datasets.io.h5 import write_sample
    from patternenhancer.Engineering.physics.ct import TomographyBase

    from .checks import CheckFailed
    from .motion import MotionSimulator
    from .simulator import Simulator, derive

    config = read_recipe(recipe_path(args.config))
    model = config.get("model", {})
    motion = not model.get("physics") and (model.get("pattern") or {}).get("type") == "motion"
    if not model.get("physics") and not motion:
        raise SystemExit(f"{args.config} has no model.physics, so there is nothing to simulate")
    settings = {k: model[k] for k in SIMULATION if k in model}
    setting = Setting.from_dict(config.get("recipe", {}).get("setting"))
    dim, device = setting.dim or "2d", args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    inputs = [(Path(root), path) for root in args.input for path in find_inputs(root)]
    if not inputs:
        raise SystemExit(f"no volumes in {', '.join(args.input)}")
    output = Path(args.output)
    if (output / "manifest.json").exists():
        raise SystemExit(f"{output} already holds a simulated set; choose a new folder")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"patternenhancer": __version__, "commit": commit(), "packages": versions(), "recipe": Path(args.config).stem,
                "setting": setting.to_dict(), "simulation": settings, "seed": args.seed, "count": args.count,
                "device": device, "samples": []}

    names = set()
    for root, path in inputs:
        volume = io.read(path)
        found = {"CT": "ct", "MR": "mri"}.get(volume.meta.get("modality"))
        modality = setting.modality or found
        if modality is None or found not in (None, modality):
            raise SystemExit(f"{path}: the recipe says modality {setting.modality}, the file {found}")
        size = volume.data.shape[1 if dim == "2d" else 2 if dim == "2d+t" else 0 if dim == "3d" else 1:]
        physics = settings.get("physics")
        if physics and physics["type"] not in ("identity", "one-of") and not {"img_size", "geometry"} & physics.keys():
            physics = {**physics, "img_size": tuple(size)}
        simulator = (MotionSimulator(**{k: v for k, v in settings["pattern"].items() if k != "type"}) if motion
                     else Simulator(**{**settings, "physics": physics}).to(device))
        operator = simulator.physics
        if tuple(getattr(operator, "img_size", None) or size) != tuple(size):
            raise SystemExit(f"{path}: images of {tuple(size)}, the recipe's operator is for {tuple(operator.img_size)}. "
                             "Leave img_size out of model.physics to take it from each volume")
        x, units = ground_truth(volume, modality, dim, isinstance(operator, TomographyBase))
        spacing = getattr(operator, "pixel_spacing", None)
        if modality == "ct" and spacing and volume.spacing and abs(spacing / volume.spacing[-1] - 1) > 0.01:
            print(f"warning: {path}: pixels of {volume.spacing[-1]:g} mm, simulated as {spacing:g} mm", file=sys.stderr)

        relative = path.relative_to(root) if path != root else Path(path.name)
        subject, n = str(volume.meta["subject"]), 1
        while (name := subject if n == 1 else f"{subject}_{n}") in names:
            n += 1
        names.add(name)
        digest = hash_input(path)
        for i in range(args.count):
            # a function of the file and the seed only, not of the other files
            seeds = [derive(args.seed, f"{relative}/{i}/{s}") for s in range(len(x))]
            try:
                sample, checks = run(simulator, x, seeds, device)
            except CheckFailed as e:
                raise SystemExit(f"{path}: check failed, nothing written for this volume: {e}") from e
            stacked = dim.startswith("2d")  # otherwise the batch axis goes
            if not stacked:
                sample = {k: v[0] for k, v in sample.items() if k != "params"} | {
                    "params": {k: v[0] for k, v in sample["params"].items()}}
            if "mask" in sample["params"]:
                sample["params"]["mask"] = sample["params"]["mask"].bool()
            meta = {**volume.meta, **units, "subject": name, "modality": modality, "dim": dim, "slices_first": stacked,
                    "seed": seeds[0], "seeds": seeds, "setting": setting.to_dict(), "synthetic_phase": simulator.phase is not None,
                    "legacy": simulator.legacy}
            file = output / (f"{name}.h5" if args.count == 1 else f"{name}_sim{i}.h5")
            write_sample(file, sample, meta, volume.affine, volume.spacing)
            manifest["samples"].append({
                "file": file.name, "subject": name, "input": str(relative), "input_sha256": digest, "modality": modality,
                "operator": physics, "fine": 1 if simulator.legacy or simulator.exact else simulator.fine, "seeds": seeds,
                "shape": list(sample["x0" if motion else "y"].shape), "checks": checks})
            (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")  # complete after every file
            print(file)


def _arguments(p):
    p.add_argument("--config", required=True, help="recipe name or YAML file; uses its recipe.setting and model.{"
                   + ",".join(SIMULATION) + "}")
    p.add_argument("--input", required=True, nargs="+", help="volume files, DICOM series folders, or folders of them")
    p.add_argument("--output", required=True, help="new folder")
    p.add_argument("--seed", type=int, default=1701, help="seed of masks, noise, phase and coils")
    p.add_argument("--count", type=int, default=1, help="simulations per volume, each with its own masks and noise")
    p.add_argument("--device", help="the same seed gives other noise on another kind of device")


simulate.arguments = _arguments
