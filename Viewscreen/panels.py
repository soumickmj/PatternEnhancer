"""Callbacks of the Find, Simulate, Configure and View tabs. Plain functions: `roots` first, then the form values."""
import tempfile
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
import yaml
from matplotlib.figure import Figure

from .actions import AXIS_NAMES, capture, command_line, config_arg, lines, record, safe_path, setting_args

FORM = ("max_epochs", "lr", "batch_size")  # main recipe fields: trainer.max_epochs, model.lr, data.batch_size
SECTION = {"max_epochs": "trainer", "lr": "model", "batch_size": "data"}


# ---- Find
def setting_from(values):
    """`values`: one entry per axis in AXIS_NAMES, then the parameter text."""
    from patternenhancer.Bridge.Registry import Setting

    named = dict(zip(AXIS_NAMES, values))
    params = {k: yaml.safe_load(v) for k, v in (line.split("=", 1) for line in lines(values[len(AXIS_NAMES)]))}
    return Setting(**{a: named[a] or None for a in AXIS_NAMES}, params=params), named


def find(*values):
    from patternenhancer.Bridge.Registry import query

    setting, named = setting_from(values)
    answer = query(setting)
    ready = [[c.id, c.arch, c.data, c.method, c.licence] for c in answer.ready]
    near = [[c.id, d, c.arch, c.data, c.method] for d, c in answer.finetunable]
    recipes = [[r.name, r.status, r.arch] for r in answer.recipes]
    possible = [[a.name, a.paper] for a in answer.possible]
    names = [r[0] for r in ready + near + recipes + possible]
    command = command_line(["list", *setting_args({**named, "params": values[len(AXIS_NAMES)]})])
    return ready, near, recipes, possible, command, gr.update(choices=names, value=None)


def card_details(name):
    """The card of a weight, the head of a recipe, or the capability of an architecture."""
    from patternenhancer.Bridge.Registry import architectures, recipes, weight_cards

    if name in (cards := weight_cards()):
        return cards[name].to_dict()
    if name in (known := recipes()):
        r = known[name]
        return {"name": r.name, "status": r.status, "arch": r.arch, "setting": r.setting.to_dict(), "file": str(r.path)}
    if name in (archs := architectures()):
        a = archs[name]
        return {"name": a.name, "paper": a.paper, "capability": a.capability.__dict__}
    return {}


# ---- figures shared by Simulate and View
def to_2d(t):
    a = np.abs(t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)).astype(float)
    while a.ndim > 2:
        a = a[0]
    return a


def figure(panels):
    """panels: (title, 2D array, (vmin, vmax) or None, colormap)."""
    fig = Figure(figsize=(3.2 * len(panels), 3.4))
    for ax, (title, img, limits, cmap) in zip(fig.subplots(1, len(panels), squeeze=False)[0], panels):
        ax.imshow(img, cmap=cmap, vmin=limits and limits[0], vmax=limits and limits[1])
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    return fig


# ---- Simulate
def preview(roots, config, path, use_phantom, index, seed):
    """One slice through the same Simulator and seeds as `patternenhancer simulate --seed S --count 1`."""
    import torch

    from patternenhancer.Bridge.Registry import Setting
    from patternenhancer.Engineering.datasets import io
    from patternenhancer.Engineering.datasets.phantom import Phantom
    from patternenhancer.Engineering.physics.ct import TomographyBase
    from patternenhancer.Engineering.simulate.command import SIMULATION, ground_truth
    from patternenhancer.Engineering.simulate.simulator import Simulator, derive

    recipe = yaml.safe_load(Path(_recipe_file(roots, config)).read_text())
    model, setting = recipe["model"], Setting.from_dict(recipe["recipe"]["setting"])
    if (setting.dim or "2d") != "2d":
        raise ValueError("the preview is for 2D recipes; run the whole set to see the others")
    settings = {k: model[k] for k in SIMULATION if k in model}
    physics = settings["physics"]
    if use_phantom:
        size = physics.get("img_size") or (256, 256)
        window = (-1000, 1000) if setting.modality == "ct" else None
        data = torch.stack([Phantom(size, length=8, window=window)[i]["x"][0] for i in range(8)])
        volume, name = io.Volume(data=data, meta={"subject": "phantom"}), "phantom"
    else:
        file = safe_path(roots, path)
        volume, name = io.read(file), file.name
    size = tuple(volume.data.shape[1:])
    if physics["type"] not in ("identity", "one-of") and not {"img_size", "geometry"} & physics.keys():
        physics = {**physics, "img_size": size}
    simulator = Simulator(**{**settings, "physics": physics})
    x, _ = ground_truth(volume, setting.modality or "mri", "2d", isinstance(simulator.physics, TomographyBase))
    i = min(int(index), len(x) - 1)
    out = simulator(x[i:i + 1], [derive(int(seed), f"{name}/0/{i}")])
    measure = out["params"].get("mask", out["y"])
    panels = [("ground truth x", to_2d(out["x"]), None, "gray"),
              ("mask" if "mask" in out["params"] else "measurement y", to_2d(measure), None, "gray"),
              ("x0", to_2d(out["x0"]), None, "gray")]
    if out["x0"].shape == out["x"].shape:
        panels.append(("|x0 - x|", to_2d(out["x0"] - out["x"]), None, "magma"))
    return figure(panels), f"slice {i} of {len(x)}, seed derived from {int(seed)}"


def _recipe_file(roots, config):
    from patternenhancer.Bridge.cli import recipe_path

    return recipe_path(config_arg(roots, config))


# ---- Configure
def load_recipe(roots, name):
    text = Path(_recipe_file(roots, name)).read_text()
    return (text, *_form_values(text))


def _form_values(text):
    config = yaml.safe_load(text) or {}
    return tuple((config.get(SECTION[k]) or {}).get(k) for k in FORM)


def apply_form(text, *values):
    """Set the form fields in the YAML (comments in the text are not kept)."""
    config = yaml.safe_load(text) or {}
    for key, value in zip(FORM, values):
        if value not in (None, ""):
            config.setdefault(SECTION[key], {})[key] = value
    return yaml.safe_dump(config, sort_keys=False)


def validate(text):
    """Instantiate through LightningCLI: `patternenhancer train --config FILE --print_config`."""
    if not isinstance(yaml.safe_load(text), dict):
        raise ValueError("the YAML is not a mapping")
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "config.yaml"
        file.write_text(text)
        code, out, err = capture(["train", "--config", str(file), "--output", str(Path(folder) / "weight"), "--print_config"])
    return "valid" if code == 0 else "invalid:\n" + "\n".join(err.strip().splitlines()[-12:])


def save_config(roots, path, text, overwrite):
    """Save under the roots; an existing file is only replaced when `overwrite` is ticked."""
    target = safe_path(roots, path, exist=False)
    if target.suffix not in (".yaml", ".yml"):
        raise ValueError("the file name must end in .yaml or .yml")
    if not isinstance(yaml.safe_load(text), dict):
        raise ValueError("the YAML is not a mapping")
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} exists: choose another name or tick overwrite")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    record(target.parent, ["train", "--config", str(target), "--output", "NEW_WEIGHT_FOLDER"], text)
    return f"saved {target}\n{command_line(['train', '--config', str(target), '--output', 'NEW_WEIGHT_FOLDER'])}"


# ---- View
@lru_cache(maxsize=8)
def _load(path, stamp):
    from patternenhancer.Engineering.datasets import io

    data = io.read(path).data
    data = data.abs() if data.is_complex() else data
    return (data[0] if data.ndim == 4 else data).float().numpy()


def load_volume(roots, path):
    file = safe_path(roots, path)
    return _load(str(file), file.stat().st_mtime_ns)


def volume_info(roots, axis, *paths):
    """Slider limits for the loaded volumes."""
    shapes = [load_volume(roots, p).shape for p in paths if p]
    if not shapes:
        raise ValueError("give an input, an output or a reference")
    top = min(s[int(axis)] for s in shapes) - 1
    return gr.update(maximum=top, value=top // 2), "shapes: " + ", ".join(map(str, shapes))


def view(roots, input, output, reference, axis, index, level, width):
    """Panels for one slice and, with a reference, metrics of the input and of the output on that slice."""
    from patternenhancer.Engineering import metrics

    names = ("input", "output", "reference")
    volumes = {n: load_volume(roots, p) for n, p in zip(names, (input, output, reference)) if p}
    if not volumes:
        raise ValueError("give an input, an output or a reference")
    axis = int(axis)
    slices = {n: np.take(v, min(int(index), v.shape[axis] - 1), axis=axis) for n, v in volumes.items()}
    if width and width > 0:
        limits = (level - width / 2, level + width / 2)
    else:
        limits = (min(s.min() for s in slices.values()), max(s.max() for s in slices.values()))
    panels = [(n, s, limits, "gray") for n, s in slices.items()]
    result = {}
    if "reference" in slices:
        ref, rng = slices["reference"], float(volumes["reference"].max() - volumes["reference"].min())
        for n in ("input", "output"):
            if n in slices and slices[n].shape == ref.shape:
                diff = slices[n] - ref
                panels.append((f"{n} - reference", diff, (-np.abs(diff).max() or -1, np.abs(diff).max() or 1), "seismic"))
                result[n] = {"psnr": metrics.psnr(slices[n], ref, rng), "ssim": metrics.ssim(slices[n], ref, rng, "slice"),
                             "rmse": metrics.rmse(slices[n], ref), "nrmse": metrics.nrmse(slices[n], ref, rng),
                             "data_range": rng, "on": "this slice"}
            elif n in slices:
                result[n] = "shape differs from the reference: no metrics"
    elif {"input", "output"} <= slices.keys() and slices["input"].shape == slices["output"].shape:
        diff = slices["output"] - slices["input"]
        panels.append(("output - input", diff, (-np.abs(diff).max() or -1, np.abs(diff).max() or 1), "seismic"))
    return figure(panels), result
