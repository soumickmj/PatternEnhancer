# Python interface

This page shows how to use PatternEnhancer from Python: the registry of architectures, recipes and weights, the physics operators, the
simulator, data sets and file readers, losses and metrics, training, and inference. Everything the command line does is built from these
functions. The blocks run one after the other as one script: later blocks use the variables of earlier ones (`x`, `dataset`, `engine`, `volume`). The
output below is from one run of all blocks together, on the CPU, with the environment variable `PATTERNENHANCER_WEIGHTS_PATH` pointing at an
empty folder, so that only the weights of the lock file are known. Run it in an empty folder: it writes `out/`, `weights/` and `demo.yaml`, and
a second run in the same folder stops at the first file that exists (`FileExistsError`). The first block imports `numpy` and `torch` and sets
the seeds.

```bash
python -c "from patternenhancer.Bridge.Registry import architectures; print(len(architectures()))"
```

```text
27
```

!!! note
    Import everything through the package: `from patternenhancer.Bridge.Registry import ...`. Never `import Bridge`. Importing
    `patternenhancer.Engineering.physics` and `deepinv` takes some seconds, and on a busy machine much longer.

## What is public

Names below are meant for import. Their signatures may change before version 1.0 (the version is 0.1.0).

| Module | Public names |
| --- | --- |
| `patternenhancer.Bridge.Registry` | `architectures`, `get_arch`, `build_model`, `register`, `Capability`, `Setting`, `query`, `recipes`, `Recipe`, `weight_cards`, `WeightCard`, `resolve`, `lineage`, `load_engine`, `save_weight` |
| `patternenhancer.Bridge.AuxiliaryEngines.ReconEngine` | `ReconEngine`, the one `LightningModule` |
| `patternenhancer.Bridge.AuxiliaryEngines.Inference` | `reconstruct_slices`, `reconstruct_patches`, `reconstruct_dynamic`, `super_resolve`, `reconstruct_measurements`, `resize_volume` |
| `patternenhancer.Bridge.AuxiliaryEngines.Uncertainty` | `uncertainty`, `Uncertain` |
| `patternenhancer.Bridge.MainEngine` | `Engine` (training and fine-tuning) |
| `patternenhancer.Engineering.physics` | `build_physics`, `OPERATORS`, `Operator`, `register_operator` |
| `patternenhancer.Engineering.simulate` | `Simulator` |
| `patternenhancer.Engineering.datasets` | `build_dataset`, `register_dataset`, `DATASETS` |
| `patternenhancer.Engineering.datasets.io` | `read`, `write`, `Volume`, `FORMATS`, `register_format` |
| `patternenhancer.Engineering.losses` | `build_loss`, `register_loss`, `LOSSES` |
| `patternenhancer.Engineering.metrics` | the metric functions (`ssim`, `psnr`, `rmse`, `nrmse`, `uqi`, `magnitude_metrics`, `phase_metrics`, `roi_metrics`, `hu_accuracy`, `nps_2d`, `nps_radial`, `mtf_from_edge`, `mtf_from_disc`, `ssim_legacy`) |

Internal, with no promise that they stay as they are:

- `patternenhancer.Bridge.cli` (apart from the `command` decorator), `Bridge.weights_command`, `Bridge.finetune`, and every
  function whose name starts with an underscore.
- `patternenhancer.Viewscreen` (the browser interface), `patternenhancer.Shuttlebay` (job launcher), `patternenhancer.Transporter`
  (checkpoint converters and the old-format Hub reader), `patternenhancer.TenForward` (evaluation, profiling and explanation code behind
  their commands) and `patternenhancer.utils`.
- `patternenhancer.executors` (the per-task recipes and scripts), `patternenhancer.Engineering.simulate.checks`, `command` and
  `motion`, the format modules of `datasets/io` (use `io.read` and `io.write`), `Engineering.peft` (use `Engine(..., method=...)`)
  and the modules inside `Bridge/WarpDrives` (use `build_model`).
- Everything under `Bridge/Registry` that is not exported by its `__init__`, such as `LOCK_FILE` and `read_card`.

## Architectures: list, ask, build

`architectures()` imports every package of `Bridge/WarpDrives` once and returns `{name: Arch}`. An `Arch` has `name`, `factory` (the
class), `capability`, `paper` and `model_ids` (legacy NCC1701 model IDs and their arguments). `build_model(name, **arch_args)` builds
the network. Names and legacy IDs both work.

```python
import numpy as np
import torch

torch.manual_seed(0)
np.random.seed(0)

from patternenhancer.Bridge.Registry import architectures, get_arch, build_model

archs = architectures()
print(len(archs), "architectures")
print(sorted(archs)[:4], "...")
arch = archs["reconresnet"]
print(arch.name, arch.paper, arch.capability.needs_physics, arch.capability.memory)
print(arch.model_ids, arch.capability.dim, arch.capability.task)
```

```text
27 architectures
['beyondnyquist-densenet', 'beyondnyquist-unet', 'centre-ksp-moco', 'ddos-unet'] ...
reconresnet 10.1016/j.compbiomed.2022.105321 False medium
{0: {}} ('2d', '3d') ('recon', 'sr', 'denoise', 'moco')
```

```python
net = build_model("reconresnet", res_blocks=1, starting_nfeatures=4)
print(type(net).__name__, sum(p.numel() for p in net.parameters()), "parameters")
print(net(torch.rand(1, 1, 32, 32)).shape)

entry, defaults = get_arch(0)  # a legacy NCC1701 modelID also works
print(entry.name, defaults)
```

```text
ReconResNet 7959 parameters
torch.Size([1, 1, 32, 32])
reconresnet {}
```

`build_model` gives the plain `torch.nn.Module`. The arguments are the `arch_args` of a recipe; the [models page](models.md) lists them for each
architecture.

## Ask what exists for a setting

A `Setting` is a point on the axes `modality`, `task`, `dim`, `sampling`, `pattern`, `domain`, `dtype` and `coils`, plus free `params`. An
unset axis means "any" in a query. `query(setting)` returns an `Answer` with four lists: `ready` (weights whose setting matches: run
`infer`), `finetunable` (`(distance, weight)`, nearest first: run `finetune`), `recipes` (tested ones first) and `possible`
(architectures that could do it but have no recipe). It is what `patternenhancer list` prints.

```python
from patternenhancer.Bridge.Registry import Setting, query

setting = Setting(modality="mri", task="recon", dim="2d", sampling="radial", params={"spokes": 30})
answer = query(setting)
print("ready:", [c.id for c in answer.ready][:3])
print("finetunable:", [(d, c.id) for d, c in answer.finetunable][:2])
print("recipes:", [(r.name, r.status) for r in answer.recipes][:3])
print("possible:", [a.name for a in answer.possible])
print(setting.to_dict())
print(Setting.from_dict({"modality": "mri", "spokes": 30}).params)
try:
    Setting(modality="pet")
except ValueError as error:
    print("ValueError:", error)
```

```text
ready: ['reconresnet/mri-recon-2d-radial30-ds6mra', 'reconresnet/mri-recon-2d-radial30-ixit1guys-s60to90', 'reconresnet/mri-recon-2d-radial30-ixit1hh-s60to90']
finetunable: [(0.1, 'reconresnet/mri-recon-2d-radial60-ixit1guys-s60to90'), (0.1, 'reconresnet/mri-recon-2d-radial60-ixit1hh')]
recipes: []
possible: ['unet3d', 'unet-mss', 'reconresnet', 'diffusion-diffpir', 'pd-net', 'pd-unet', 'shuffleunet']
{'modality': 'mri', 'task': 'recon', 'dim': '2d', 'sampling': 'radial', 'params': {'spokes': 30}}
{'spokes': 30}
ValueError: modality='pet' is not one of ('mri', 'ct')
```

The invalid value is refused when the setting is made. `Setting.from_dict` takes any key that is not an axis as a parameter.

## Recipes, weight cards, lineage

`recipes()` returns `{name: Recipe}` with `status`, `setting`, `arch` and `path` (the YAML file). `weight_cards()` returns `{id: WeightCard}`:
the lock file's weights, whose `path` is an `hf://` address until the first use, and every weight folder found in
`PATTERNENHANCER_WEIGHTS_PATH`, `PATTERNENHANCER_WEIGHTS` and the cache. `lineage(weight)` is the weight and its ancestors, newest
first. The fields of a card are in [cards](../cards.md).

```python
from patternenhancer.Bridge.Registry import lineage, recipes, weight_cards

all_recipes = recipes()
print(len(all_recipes), "recipes;", all_recipes["reconresnet-2d-varden1d30"].status)
cards = weight_cards()
print(len(cards), "weight cards in the lock file or on this machine")
card = cards["reconresnet/mri-recon-2d-radial30-ds6mra"]
print(card.arch, card.licence, card.method, card.path.split("@")[0].split("/")[-1])  # hf://<owner>/<repository>@<revision>
print([c.id for c in lineage("reconresnet/mri-recon-2d-radial30-ds6mra")])
```

```text
57 recipes; tested
27 weight cards in the lock file or on this machine
reconresnet Apache-2.0 scratch NCC1701_ReconResNet2D_DS6MRA_Radial30
['reconresnet/mri-recon-2d-radial30-ds6mra']
```

`resolve(weight)` finds a weight (by id, `id@<12 hex digits>`, folder or `hf://` address), downloads it if it must, and checks its
SHA-256 against the card and the lock file. It raises `ValueError` on a mismatch, `KeyError` for an unknown id. See [weights](../weights.md).

## Physics operators

`build_physics({"type": name, **args})` builds an operator. The names are in `OPERATORS` after the first call (see the
[operators page](operators.md) for each one). An operator is a DeepInverse `LinearPhysics` with extra methods: `A`, `A_adjoint`, `init(y)`
(the first image), `transform` and `backproject` (the steps inside unrolled networks), `encode`, `refine`, `update(**params)` for per-sample
tensors, and `relative_adjoint_error(x)`.

```python
from patternenhancer.Engineering.physics import OPERATORS, build_physics

physics = build_physics({"type": "cartesian", "img_size": [32, 32]})
print(sorted(OPERATORS))
x = torch.rand(1, 1, 32, 32)
y = physics.A(x)
print(y.dtype, y.shape, physics.A_adjoint(y).shape, physics.init(y).dtype)
print("adjoint error", physics.relative_adjoint_error(x.to(torch.cfloat)) < 1e-4)

ct = build_physics({"type": "ct-parallel", "img_size": [32, 32], "n_angles": 24, "n_detectors": 48, "arc": 180})
sinogram = ct.A(x)
print(sinogram.shape, ct.backproject(sinogram).shape)  # sinogram: (B, 1, detectors, angles)
```

```text
['cartesian', 'cartesian3d', 'ct-cone', 'ct-fan', 'ct-parallel', 'identity', 'multicoil', 'nufft', 'one-of', 'radial-sinogram', 'sr-ct', 'sr-ct-fourier', 'sr-image', 'sr-kspace', 'stack-of-stars']
torch.complex64 torch.Size([1, 1, 32, 32]) torch.Size([1, 1, 32, 32]) torch.complex64
adjoint error True
torch.Size([1, 1, 48, 24]) torch.Size([1, 1, 32, 32])
```

## The simulator

`Simulator(physics, pattern, noise, fine=2.0, legacy=False, phase=None, coils=None)` makes measurements from ground truth: it draws the
operator's per-sample parameters from the pattern and the seed, applies the operator, adds noise and makes the first image. Call it as
`simulator(x, seeds)` with one integer seed per sample, on any device. This is what the engine does inside every training step. The same
seeds give the same masks and the same noise.

```python
from patternenhancer.Engineering.datasets import build_dataset
from patternenhancer.Engineering.simulate import Simulator

dataset = build_dataset({"type": "phantom", "size": [32, 32], "length": 4})
item = dataset[0]
print(item["x"].shape, item["meta"])
x = torch.stack([dataset[i]["x"] for i in range(2)])
simulator = Simulator({"type": "cartesian", "img_size": [32, 32]},
                      pattern={"type": "varden1d", "fraction": 0.3}, noise={"type": "gaussian", "snr_db": 25})
batch = simulator(x, seeds=[0, 1])
print({k: (tuple(v.shape), v.dtype) for k, v in batch.items() if k != "params"}, list(batch["params"]))
print("same seeds, same data:", torch.equal(batch["y"], simulator(x, seeds=[0, 1])["y"]))
```

```text
torch.Size([1, 32, 32]) {'subject': 'phantom0', 'seed': 0}
{'x': ((2, 1, 32, 32), torch.float32), 'y': ((2, 1, 32, 32), torch.complex64), 'x0': ((2, 1, 32, 32), torch.complex64)} ['mask']
same seeds, same data: True
```

## Data sets and files

`build_dataset({"type": name, **args})` builds a data set: `phantom`, `slices`, `patches`, `pairs`, `measurements`, `fastmri` and `dynamic`
(see [file formats](data-formats.md)). Items are dicts with `x` and `meta`. `datasets.io.read(path)` returns a `Volume`; `io.write(volume,
path)` writes it back in the format it was read from, with the same affine and header, and never overwrites a file. A `Volume` holds `data`
`(D, H, W)` (or `(T, D, H, W)`), `affine`, `spacing` `(D, H, W)` in mm, `format`, `meta`, `extra` (raw measurements) and `source`. The formats
are `nifti`, `npy`, `mat`, `h5`, `fastmri`, `dicom` and `ismrmrd`; the last one needs the extra `raw`.

```python
from patternenhancer.Engineering.datasets import io

volume = io.Volume(torch.rand(4, 16, 16), np.eye(4), (1.0, 1.0, 1.0), format="nifti", meta={"subject": "demo"})
path = io.write(volume, "out/volume.nii.gz")
back = io.read(path)
print(path, back.data.shape, back.spacing, back.format, back.meta)
print(sorted(io.FORMATS))
try:
    io.write(volume, "out/volume.nii.gz")
except FileExistsError as error:
    print("FileExistsError:", error)
```

```text
out/volume.nii.gz torch.Size([4, 16, 16]) (1.0, 1.0, 1.0) nifti {'subject': 'volume'}
['dicom', 'fastmri', 'h5', 'ismrmrd', 'mat', 'nifti', 'npy']
FileExistsError: out/volume.nii.gz
```

## Losses and metrics

`build_loss(name or {"type": name, **args})` builds a loss that is called `loss(out, target)`. The metrics are functions of numpy arrays or
torch tensors with an explicit `data_range`. Their definitions are in `metrics.DEFINITIONS`; the [evaluate page](evaluate.md) shows the
command that uses them.

```python
from patternenhancer.Engineering.losses import LOSSES, build_loss
from patternenhancer.Engineering import metrics

loss = build_loss({"type": "ssim"})  # the first call imports every module of the losses package
print(sorted(LOSSES))
out, target = torch.rand(2, 1, 32, 32), torch.rand(2, 1, 32, 32)
print(float(build_loss("l1")(out, target)), float(loss(out, target)))
vol, gt = np.random.rand(16, 32, 32), np.random.rand(16, 32, 32)
print(round(metrics.psnr(vol, gt, data_range=1.0), 2), round(metrics.ssim(vol, gt, data_range=1.0), 3),
      round(metrics.rmse(vol, gt), 3))
```

```text
['complex-l1', 'l1', 'magnitude-phase', 'mixed-gradient', 'mse', 'msssim', 'perceptual', 'restoration', 'rmse', 'ssim', 'ssim3d-legacy']
0.3283042907714844 0.9724416732788086
7.73 -0.03 0.411
```

The numbers above are for two random arrays: they only show how to call the functions.

## The engine in memory

`ReconEngine` is the only `LightningModule`. It has the arguments of the `model:` section of a recipe. `engine.reconstruct(batch)` returns the
image in physical units: with `x` in the batch it simulates the measurements, as in training; with `x0` (and `y`) it uses them as they are.
Call `engine.eval()` and `torch.no_grad()` first.

```python
from patternenhancer.Bridge.AuxiliaryEngines.ReconEngine import ReconEngine

engine = ReconEngine("reconresnet", {"res_blocks": 1, "starting_nfeatures": 4},
                     physics={"type": "cartesian", "img_size": [32, 32]},
                     pattern={"type": "varden1d", "fraction": 0.3}, noise={"type": "gaussian", "snr_db": 25})
engine.eval()
with torch.no_grad():
    image = engine.reconstruct({"x": x, "meta": {"seed": [0, 1]}})
print(image.shape, image.dtype)
```

```text
torch.Size([2, 1, 32, 32]) torch.float32
```

## Train from Python

`Engine(config, output=None, parent=None, method=None, adapt=None, weight_id="", keep_adapter=False)` is what `patternenhancer train` calls.
`config` is a list of LightningCLI arguments, `["--config=recipe.yaml", "--trainer.max_epochs=1"]`. With `output` the folder becomes a weight
(best validation loss, and a card). `.engage()` trains and returns the LightningCLI (`.model`, `.datamodule`, `.trainer`); `engage(run=False)`
builds everything without training. The same command with the same `output` continues an interrupted run, and a folder that holds a finished
weight is refused with `FileExistsError`.

```python
import yaml
from pathlib import Path
from patternenhancer.Bridge.MainEngine import Engine

recipe = {
    "recipe": {"status": "experimental", "notes": "demo",
               "setting": {"modality": "mri", "task": "recon", "dim": "2d", "sampling": "cartesian", "pattern": "varden1d",
                           "domain": "image", "dtype": "real", "coils": "single", "params": {"fraction": 0.3}}},
    "model": {"arch": "reconresnet", "arch_args": {"res_blocks": 1, "starting_nfeatures": 4},
              "physics": {"type": "cartesian", "img_size": [32, 32]}, "pattern": {"type": "varden1d", "fraction": 0.3},
              "noise": {"type": "gaussian", "snr_db": 25}, "loss": "l1", "lr": 0.003},
    "data": {"train": {"type": "phantom", "size": [32, 32], "length": 8},
             "val": {"type": "phantom", "size": [32, 32], "length": 2, "seed": 1}, "batch_size": 2},
    "trainer": {"max_epochs": 2, "accelerator": "cpu", "devices": 1, "logger": False, "enable_progress_bar": False,
                "enable_model_summary": False},
}
Path("demo.yaml").write_text(yaml.safe_dump(recipe))
Engine(["--config=demo.yaml"], output="weights/demo-weight").engage()
```

```text
Seed set to 1701
...
`Trainer.fit` stopped: `max_epochs=2` reached.
reconresnet/demo-weight: weights/demo-weight
```

## Fine-tune from Python

With `parent` (a weight id or folder) and `method` the same class fine-tunes. `method` is `{"type": ...}` with `full`, `partial`, `norm`,
`lora`, `dora`, `ia3`, `loha`, `lokr`, `oft` or `self-supervised`, plus options such as `rank`. The architecture comes from the parent, and
the card records `parent` and `method`. See [fine-tuning](finetune.md).

```python
Engine(["--config=demo.yaml"], output="weights/demo-tuned", parent="weights/demo-weight",
       method={"type": "lora", "rank": 2}).engage()
```

```text
Seed set to 1701
...
lora: trains 1404 parameters, the network has 7959
...
`Trainer.fit` stopped: `max_epochs=2` reached.
reconresnet/demo-tuned: weights/demo-tuned
```

## Load a weight and run it

`load_engine(weight)` returns `(engine in evaluation mode, card)`. An adapter is merged into its parent, which must be available. The functions of
`Inference` run an engine on a whole volume: `reconstruct_slices` for 2D networks (input `(D, H, W)` of first images), `reconstruct_patches`
for 3D networks with Hann-blended overlapping patches, `reconstruct_dynamic` for series with a prior, `super_resolve` for thick-slice CT, and
`reconstruct_measurements` for raw data. `Uncertain(engine, method, samples)` wraps an engine so that the same calls return the mean of several
runs; after `replay()` the same calls return the standard deviation, without computing anything. The methods of `Uncertain` are `mc-dropout`,
`weight-noise` and `tta` (see [uncertainty](uncertainty.md)). The function `uncertainty(engine, batch, method, samples=8, seed=0, scale=0.01,
members=())` behind it works on one batch and returns `(mean, std)`. It has a fourth method, `ensemble`, that exists in Python only: give the
other engines in `members` (a list of engines); the ensemble is the engine and its members.

```python
from patternenhancer.Bridge.Registry import lineage, load_engine, resolve

engine, card = load_engine("weights/demo-weight")
print(card.id, card.arch, card.method, card.sha256[:12], card.metrics)
print([c.id for c in lineage("weights/demo-tuned")])
print(resolve("weights/demo-weight").path)
print(sorted(p.name for p in Path("weights/demo-weight").iterdir()))
```

```text
reconresnet/demo-weight reconresnet scratch c95b2961c8bd {'val_loss': 0.131087}
['reconresnet/demo-tuned', 'reconresnet/demo-weight']
weights/demo-weight
['README.md', 'config.json', 'model.safetensors', 'run']
```

```python
from patternenhancer.Bridge.AuxiliaryEngines import Inference
from patternenhancer.Bridge.AuxiliaryEngines.Uncertainty import Uncertain

volume = torch.stack([dataset[i]["x"][0] for i in range(4)])  # (D, H, W), the zero-filled images of a scan would go here
print(Inference.reconstruct_slices(engine, volume).shape)
runner = Uncertain(engine, "tta", samples=4)
mean = Inference.reconstruct_slices(runner, volume)
spread = Inference.reconstruct_slices(runner.replay(), volume)
print(mean.shape, bool(spread.max() >= 0))
```

```text
torch.Size([4, 32, 32])
torch.Size([4, 32, 32]) True
```

The `infer` command does more than these functions: it reads the file, picks the route that fits the weight, writes the file and a provenance
file ([infer](infer.md)). From Python you handle the arrays yourself.

## Save your own weight

`save_weight(folder, state_dict, config, card)` writes the three files of a weight folder (`model.safetensors`, `config.json`, `README.md`) and
fills in the hash. `config` holds the arguments of `ReconEngine`. The card needs an `id` of the form `<architecture>/<name>`, the architecture and a
`Setting`. To add a checkpoint that someone else trained, `patternenhancer weights add` is easier ([extending](extending.md)).

```python
from patternenhancer.Bridge.Registry import Setting, WeightCard, save_weight

net = build_model("reconresnet", res_blocks=1, starting_nfeatures=4)
config = {"arch": "reconresnet", "arch_args": {"res_blocks": 1, "starting_nfeatures": 4}, "norm": "input"}
mine = WeightCard(id="reconresnet/my-weight", arch="reconresnet", licence="CC0-1.0",
                  setting=Setting(modality="mri", task="recon", dim="2d"), data="random weights", method="scratch")
saved = save_weight("weights/my-weight", net.state_dict(), config, mine)
print(saved.sha256[:12], sorted(p.name for p in Path("weights/my-weight").iterdir()))
print(load_engine("weights/my-weight")[1].id)
```

```text
bf1ca1cd2db1 ['README.md', 'config.json', 'model.safetensors']
reconresnet/my-weight
```

## Errors you may meet

| Error | Cause and what to do |
| --- | --- |
| `KeyError: unknown architecture 'x'; known: ...` | A wrong name in `get_arch` or `build_model`. The message lists the names |
| `ValueError: modality='pet' is not one of ('mri', 'ct')` | A `Setting` axis with a value that does not exist |
| `KeyError: unknown operator ...` | A wrong `type` in `build_physics`; the message lists `OPERATORS` |
| `KeyError: unknown loss ...` or `unknown data set ...` | The name is not registered; the message lists the names |
| `FileExistsError` from `io.write` or `Engine` | The target exists. Nothing is overwritten: choose another path |
| `ValueError: ... has hash ..., expected ...` from `resolve` | The weight file changed after the card was written, or is damaged. Fetch it again |
| `KeyError: unknown weight ...` | The id is not in the lock file or in a folder of `PATTERNENHANCER_WEIGHTS_PATH` |
| `RuntimeError: this model has no weights` | `drunet-pnp`, `ram` and `diffusion-diffpir` need `pretrained` (see [models](models.md)) |
