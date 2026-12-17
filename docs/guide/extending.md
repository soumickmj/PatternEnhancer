# Extend PatternEnhancer

This page shows how to add your own architecture, operator, sampling pattern, loss, data set, recipe, command and weight, and where a
fine-tuning method would go. Most additions are one new file with a decorator: the code finds it by itself. The page starts with a
complete example, a small network and a recipe that trains on phantoms, and then lists the rules for each kind of addition.

!!! note
    Read the [developer contract](../contract.md) before you add code. It fixes the interfaces (tensor shapes, the FFT, the batch keys,
    the operator methods). This page shows how to use them. Where the two differ, the code wins.

## Work in a copy

You change the code of the package, so work in your own clone of the repository with an editable install ([install](../install.md)).
To try something out without touching your clone, copy it and put the copy first on the Python path:

```bash
cp -r PatternEnhancer /tmp/pe-copy
export PYTHONPATH=/tmp/pe-copy/src          # patternenhancer now comes from the copy
python -c "import patternenhancer; print(patternenhancer.ROOT)"
```

```text
/tmp/pe-copy
```

Everything below was run in such a copy. Never run training from the repository root: it writes logs and a `config.yaml` there. Use a
work folder.

## Where things are found

Nothing has to be added to a list, except for commands. The loader imports every module of a folder, and the decorator in the module
registers it. A module whose name starts with an underscore is skipped.

| Kind | Put the file in | Decorator or entry | Found by |
| --- | --- | --- | --- |
| Architecture | `Bridge/WarpDrives/<Family>/<Module>.py`, and the family folder needs an `__init__.py` that imports the module | `@register(name, Capability(...), paper="", model_ids=None)` from `patternenhancer.Bridge.Registry` | `architectures()` imports every package of `Bridge/WarpDrives` |
| Operator | `Engineering/physics/<module>.py` | `@register_operator(name)` | `build_physics` imports every module of the folder |
| Sampling pattern | `Engineering/simulate/patterns.py` (the same file) | `@register_pattern(name)` | the simulator imports this one file; a pattern in another file is not found |
| Noise | the `NOISE` table in `Engineering/simulate/noise.py` | a function `(y, mask, generator, **args)` | `add_noise` |
| Loss | `Engineering/losses/<module>.py` | `@register_loss(name)` | `build_loss` imports every module of the folder |
| Data set | `Engineering/datasets/<module>.py` | `@register_dataset(name)` | `build_dataset` imports every module of the folder |
| File format | `Engineering/datasets/io/<module>.py` | `@register_format(name, accepts)` | `io.read` and `io.write` |
| Recipe | `executors/<Task>/recipes/<name>.yaml` | the file name is the recipe name; names must be unique over all folders | `recipes()` globs `executors/*/recipes/*.yaml` |
| Command | any module, then add its dotted name to `MODULES` in `Bridge/cli.py` | `@command(name, help)` | `build_parser` imports the modules of `MODULES` |
| Fine-tuning method | `Engineering/peft/methods.py` and `METHODS` in `Bridge/finetune.py` | an `if` branch, no decorator | `apply_method` |

!!! warning
    The registries are filled when they are first used. `sorted(LOSSES)` right after `import` gives only what was imported by
    chance. Call `build_loss(...)` (or `build_physics`, `build_dataset`) first.

## Rules for every addition

- Import through the package: `from patternenhancer.Bridge.Registry import ...`. Inside a package use relative imports. Never
  `import Bridge`.
- Heavy imports go inside functions of commands, so that `patternenhancer --help` stays fast.
- Randomness takes a `torch.Generator` or an integer seed. Never use the global random generator in simulation.
- A comment says why, not what. A shortcut with a known limit is marked `# shortcut: <limit>, <when to upgrade>`.
- A port of someone else's code states in the module docstring where it comes from and its licence.
- No network access, no absolute paths and no patient data in library code.

## A complete example: an architecture and a recipe

The example is a residual CNN, `tiny-residual`, with a recipe that trains it on phantoms. It is small on purpose.

### The architecture

Make the family folder `Bridge/WarpDrives/Toy/` with two files.

```python
# Bridge/WarpDrives/Toy/__init__.py
from . import TinyResidual
```

```python
# Bridge/WarpDrives/Toy/TinyResidual.py
"""A small residual CNN: the example of docs/guide/extending.md."""
from torch import nn

from patternenhancer.Bridge.Registry import Capability, register


@register(
    "tiny-residual",
    Capability(modality=("mri",), task=("recon", "denoise"), dim=("2d",), sampling=("cartesian",), memory="low"),
    paper="",  # no paper: leave it empty
)
class TinyResidual(nn.Module):
    """Image in, image out, same size: `x + CNN(x)`.

    Args:
        in_channels, out_channels: channels of the image (1 for magnitude MRI).
        features: width of the hidden layers.
        depth: number of hidden convolutions (at least 1).
    """

    def __init__(self, in_channels=1, out_channels=1, features=16, depth=3):
        super().__init__()
        if depth < 1:
            raise ValueError(f"depth={depth} must be at least 1")
        if in_channels != out_channels:
            raise ValueError("the residual connection needs as many output as input channels")
        layers, width = [], in_channels
        for _ in range(depth):
            layers += [nn.Conv2d(width, features, 3, padding=1), nn.ReLU()]
            width = features
        layers.append(nn.Conv2d(width, out_channels, 3, padding=1))
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.body(x)
```

What the pieces mean:

- `name` is what recipes and weight cards call the architecture. A second registration of a name by another class is an error.
- `Capability` says what the network accepts. An empty tuple means "any". The defaults are `dim=("2d",)`, `domain=("image",)`,
  `dtype=("real",)`, `coils=("single", "multi")`, `needs_physics=False`, `memory="low"`. `patternenhancer list` and `query` use it to
  offer your architecture for matching settings, and the recipe tests check that every recipe's setting is supported.
- A plain image network is called `net(x0)`. If your network needs the measurements, set `needs_physics=True` and write
  `forward(self, x0, y, physics)`. The engine then calls `net(x0, y=y, physics=physics)`.
- If the network returns `(image, aux)` in training mode, give it `aux_loss(aux, target, loss_fn)`. The engine adds that to the loss.
- `model_ids={0: {...}}` maps legacy NCC1701 model numbers to constructor arguments. Leave it out for a new network.
- Parameter names matter only if you want to load someone else's state dict: keep their names and load with `strict=True`.

### The recipe

A recipe is one YAML file. It needs the head `recipe:` and the sections of `ReconEngine`; see the [recipe reference](../recipe-reference.md).

```yaml
# executors/UnderRecon/recipes/tiny-residual-2d-varden1d30.yaml
recipe:
  status: experimental
  setting: {modality: mri, task: recon, dim: 2d, sampling: cartesian, pattern: varden1d, domain: image, dtype: real,
            coils: single, params: {fraction: 0.3}}
model:
  arch: tiny-residual
  arch_args: {features: 8, depth: 2}
  physics: {type: cartesian, img_size: [32, 32]}
  pattern: {type: varden1d, fraction: 0.3}
  noise: {type: gaussian, snr_db: 25}
  loss: l1
  lr: 3.0e-3
data:
  train: {type: phantom, size: [32, 32], length: 16}
  val: {type: phantom, size: [32, 32], length: 4, seed: 1}
  batch_size: 4
trainer: {max_epochs: 3, accelerator: cpu, devices: 1, precision: 32, logger: false, enable_progress_bar: false, enable_model_summary: false}
```

The status is `experimental`. A recipe may be `tested` only when the test suite trains it (see [the tests](#the-tests-a-contribution-must-pass)).
Keep `precision` in the `trainer` section: the recipe tests read `trainer.precision` of every recipe, and a recipe without it fails
`test_recipe_instantiates` with `KeyError: 'precision'`. Everything else in `trainer` is passed to Lightning.

### Run it

```bash
patternenhancer list --modality mri --task recon --dim 2d --sampling cartesian --pattern varden1d
```

```text
Ready weights (run `infer`):
  reconresnet/mri-recon-2d-varden1d05-ixit1guys-s60to90  [CC-BY-SA-4.0]
  reconresnet/mri-recon-2d-varden1d05-ixit1hh-s60to90  [CC-BY-SA-4.0]
  ...
Fine-tunable weights, nearest setting first (run `finetune`):
  reconresnet/mri-recon-2d-uniform10-ds6mra  (distance 1)
  reconresnet/mri-recon-2d-uniform1d4s-ixit1hhguys-bet  (distance 1)
  ...
Recipes (run `train`):
  ksp-reconresnet-paper  [reproduces-paper]
  reconresnet-paper-varden1d  [reproduces-paper]
  fourier-pdnet-2d-cartesian-complex  [tested]
  reconresnet-2d-varden1d30  [tested]
  dualspace-resnet-paper  [experimental]
  tiny-residual-2d-varden1d30  [experimental]
Possible, untested architectures:
  unet3d
  unet-mss
  diffusion-diffpir
  fourier-pdunet
  shuffleunet
```

Your recipe is in the list, with no change to any list in the code. The listing above is shortened (`...`): the real one has 13 ready weights. Now train it:

```bash
patternenhancer train --config tiny-residual-2d-varden1d30 --output weights/tiny
```

```text
Seed set to 1701
...
`Trainer.fit` stopped: `max_epochs=3` reached.
tiny-residual/tiny: weights/tiny
```

The folder `weights/tiny` is a weight like any other: `model.safetensors`, `config.json` and a card whose front matter
reads (shortened):

```yaml
patternenhancer:
  id: tiny-residual/tiny
  arch: tiny-residual
  setting: {modality: mri, task: recon, dim: 2d, sampling: cartesian, pattern: varden1d, domain: image, dtype: real, coils: single,
            params: {fraction: 0.3}}
  data: phantom(size=[32, 32], length=16)
  metrics: {val_loss: 0.040656}
  recipe: tiny-residual-2d-varden1d30
  method: scratch
```

`val_loss` is the L1 loss on four phantoms after three epochs. It shows that the code runs, not that the network is any good.

### Test it

Put a test next to the others. It is the least you should write for a new architecture: it builds, keeps the size, and refuses wrong
arguments.

```python
# tests/test_tiny_residual.py
import pytest
import torch

from patternenhancer.Bridge.Registry import Capability, Setting, build_model, get_arch


def test_tiny_residual_keeps_the_size_and_declares_what_it_does():
    net = build_model("tiny-residual", features=4, depth=2)
    assert net(torch.rand(2, 1, 20, 24)).shape == (2, 1, 20, 24)
    capability = get_arch("tiny-residual")[0].capability
    assert isinstance(capability, Capability)
    assert capability.supports(Setting(modality="mri", task="recon", dim="2d", sampling="cartesian"))
    assert not capability.supports(Setting(modality="ct"))
    with pytest.raises(ValueError, match="depth"):
        build_model("tiny-residual", depth=0)
```

## Other additions

All the examples below were run in the same copy. Five tests in a file `tests/test_tiny_residual.py` of that copy check them: the architecture (the test shown above), the Charbonnier loss (zero distance gives `eps`, complex input works), the adjoint of the operator, the seeded `checker` mask through a `Simulator`, and the `stripes` data set. Only the first of them is printed on this page.

### An operator

Subclass `Operator` (see `Engineering/physics/cartesian.py` as the model), implement `A`, its exact `A_adjoint` and `init`, and register it.
The operator's methods are listed in the [developer contract](../contract.md). An operator with per-sample tensors (a mask, angles) names
them in `batch_params`.

```python
# Engineering/physics/scaled.py
from .base import Operator, register_operator


@register_operator("scaled")
class Scaled(Operator):
    """A pure gain. `refine` is not defined, so simulate with `fine=1`."""

    def __init__(self, scale=0.5):
        super().__init__()
        self.scale = scale

    def A(self, x, **kwargs):
        return self.scale * x

    def A_adjoint(self, y, **kwargs):
        return self.scale * y

    def init(self, y):
        return y / self.scale
```

```python
from patternenhancer.Engineering.physics import build_physics

op = build_physics({"type": "scaled", "scale": 0.25})
print(op.relative_adjoint_error(torch.rand(2, 1, 8, 8)) < 1e-4)   # True
```

The test for a physical operator is the adjoint test: `relative_adjoint_error(x)` must be below 1e-4 in float32. Use it in your test.
An operator that cannot simulate from a finer grid says so by not defining `refine`: recipes with it set `fine: 1`.

### A sampling pattern

A pattern is a function `(shape, generator, **args) -> {param: tensor}` that returns the operator's per-sample parameters, here the `mask`
of a Cartesian operator. Put it in `Engineering/simulate/patterns.py`: that is the only file that is imported.

```python
# appended to Engineering/simulate/patterns.py
@register_pattern("checker")
def _checker(shape, generator, block=4):
    """Sample the blocks of a checkerboard, `block` lines wide, plus a random shift."""
    shift = int(torch.randint(0, 2 * block, (), generator=generator))
    rows = (np.arange(shape[-2]) + shift) // block % 2 == 0
    return _mask(np.where(rows[:, None], 1.0, 0.0) * np.ones(shape[-1]), shape)
```

Use it like any other pattern: `pattern: {type: checker, block: 4}`. Draw random numbers only from `generator`, so that the same seed gives
the same mask. If the pattern is part of a card's setting, its name must also be in `PATTERNS` of `Bridge/Registry/setting.py`, which is a
fixed list; a recipe without the `pattern` key in its setting does not need it.

### A loss

A loss is a `torch.nn.Module` called `loss(out, target)`. It sees complex images if the network returns complex images.

```python
# Engineering/losses/charbonnier.py
import torch

from . import register_loss


@register_loss("charbonnier")
class Charbonnier(torch.nn.Module):
    """mean(sqrt(|out - target|^2 + eps^2)); works for complex images too."""

    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, out, target):
        return (out - target).abs().square().add(self.eps**2).sqrt().mean()
```

In a recipe: `loss: {type: charbonnier, eps: 0.001}`. The [losses page](losses.md) lists the existing ones. Datasets scale MRI ground truth to
[0, 1]: losses and metrics can assume a data range of 1 for it.

### A data set

A data set is a `torch.utils.data.Dataset` whose items are dicts with `x` (the ground truth, `(C, H, W)` or `(C, D, H, W)`) and `meta`
(with at least `subject` and an integer `seed`). The simulator makes the measurements from `x`. See the batch table in the
[contract](../contract.md) for the other keys.

```python
# Engineering/datasets/stripes.py
import torch

from . import register_dataset


@register_dataset("stripes")
class Stripes(torch.utils.data.Dataset):
    """`length` images of `size` with vertical stripes of a random period; item 0 is always the same."""

    def __init__(self, size, length=8, seed=0):
        self.size, self.length, self.seed = tuple(size), length, seed

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        if not 0 <= i < self.length:
            raise IndexError(i)
        g = torch.Generator().manual_seed(self.seed * 100003 + i)
        period = int(torch.randint(3, 9, (), generator=g))
        columns = (torch.arange(self.size[-1]) // period) % 2
        x = columns.float().expand(*self.size).clone()
        return {"x": x[None], "meta": {"subject": f"stripes{i}", "seed": i}}
```

Use `data: {train: {type: stripes, size: [32, 32], length: 16}, ...}`. The seed in `meta` is what makes the simulated mask and noise
reproducible. For files, look at `Engineering/datasets/volumes.py` (`slices`, `patches`): they read through `io.read` and keep a small
volume cache. A new file format is a module in `Engineering/datasets/io/` that registers a reader and a writer with
`@register_format(name, accepts)`; see `nifti.py` (36 lines) and [file formats](data-formats.md).

### A recipe that uses all of it

```yaml
# tiny-checker.yaml
recipe:
  status: experimental
  setting: {modality: mri, task: recon, dim: 2d, sampling: cartesian, domain: image, dtype: real, coils: single}
model:
  arch: tiny-residual
  arch_args: {features: 8, depth: 2}
  physics: {type: cartesian, img_size: [32, 32]}
  pattern: {type: checker, block: 4}
  noise: {type: gaussian, snr_db: 25}
  loss: {type: charbonnier, eps: 0.001}
  lr: 3.0e-3
data:
  train: {type: stripes, size: [32, 32], length: 16}
  val: {type: stripes, size: [32, 32], length: 4, seed: 1}
  batch_size: 4
trainer: {max_epochs: 3, accelerator: cpu, devices: 1, precision: 32, logger: false, enable_progress_bar: false, enable_model_summary: false}
```

```bash
patternenhancer train --config tiny-checker.yaml --output weights/tiny2
```

```text
Seed set to 1701
`Trainer.fit` stopped: `max_epochs=3` reached.
tiny-residual/tiny2: weights/tiny2
```

A recipe file outside `executors/` works too (`--config` takes a file), but only a recipe in `executors/*/recipes/` appears in
`patternenhancer list`.

### A command

A command is a function `function(args)` registered with `@command(name, help)`. Options go in `function.arguments(parser)`. Unlike the
other kinds, a command module is not found by itself: add its dotted name (relative to `patternenhancer`) to `MODULES` in `Bridge/cli.py`.

```python
# TenForward/hello.py
from patternenhancer.Bridge.cli import command


@command("hello", "print the registered architectures that contain a word")
def hello(args):
    from patternenhancer.Bridge.Registry import architectures

    for name in architectures():  # heavy imports go inside the function
        if args.word in name:
            print(name)


hello.arguments = lambda p: p.add_argument("word", help="part of an architecture name")
```

```python
# Bridge/cli.py
MODULES = (..., "executors.SuperRes.pcct", "TenForward.hello")
```

```text
$ patternenhancer hello shuffle
shuffleunet
```

!!! note
    A new command must also be in the table of the README (a test compares the table with the registered commands), and
    `python docs/generate.py` has to be run so that the generated [CLI reference](../cli-reference.md) lists it.

### A fine-tuning method

There is no registry for fine-tuning methods. The method names are a fixed list, and the code that applies them is one function. A new
method means three edits:

1. `apply_method` in `Engineering/peft/methods.py`: a branch for your `type`. The function has already frozen the whole network
   (`net.requires_grad_(False)`); your branch sets `requires_grad` on what it trains, and the function returns the number of trainable
   parameters (it raises an error if there are none). For another PEFT adapter, add it to the `ADAPTERS` table (the convolution
   dimensions it supports) and to `_peft_config`.
2. `METHODS` in `Bridge/finetune.py`: the names that the `finetune` and `chain` commands accept.
3. A test in `tests/test_peft.py`.

From Python, `Engine(..., method={"type": "lora", "rank": 2})` goes straight to `apply_method` and does not check `METHODS`; see the
[fine-tuning page](finetune.md) for the methods that exist.

## Your own weights

### Add a weight you trained elsewhere: `weights add`

`patternenhancer weights add` converts a checkpoint (Lightning `.ckpt`, a `.pth.tar` or a `.safetensors` file) into a weight folder. It
builds the architecture from a recipe, loads the checkpoint with `strict=True`, runs the weight once on a phantom, writes the card, and
installs it only if the output is finite.

```bash
export PATTERNENHANCER_WEIGHTS_PATH=$PWD/my-weights      # the site folder that `weights add` installs into
mkdir -p my-weights
patternenhancer weights add weights/tiny/model.safetensors \
  --arch tiny-residual --recipe tiny-residual-2d-varden1d30 \
  --id tiny-residual/my-private --data "phantoms" --licence CC0-1.0 \
  --method scratch --notes "toy example"
```

```text
tiny-residual/my-private: my-weights/tiny-residual/my-private
Complete the card in my-weights/tiny-residual/my-private/README.md, then run `patternenhancer weights verify`.
```

(The real output prints the absolute paths.)

| Option | Meaning |
| --- | --- |
| `checkpoint` | The file to convert |
| `--arch` | The architecture name, or a legacy NCC1701 model ID |
| `--recipe` | A recipe (name or file) whose setting and `model` section the weight was trained with; the card takes its setting from it |
| `--id` | `<architecture>/<name>`; this regular expression must match: `\w[\w.-]*/\w[\w.-]*` |
| `--data`, `--licence` | Required. Text for the card; the licence of the weight. Check the terms of the training data first |
| `--arch-args KEY=VALUE ...` | Where the constructor arguments differ from the recipe's |
| `--root` | Weights folder to install into; default is the first folder in `PATTERNENHANCER_WEIGHTS_PATH` |
| `--split`, `--method`, `--parent`, `--source`, `--notes` | Optional card fields (see [cards](../cards.md)) |

It stops with an error if the id exists, if the recipe is for another architecture, if the checkpoint does not fit the architecture
exactly, or if the output of the weight on the phantom is not finite. The weight is then found by every command:

```bash
patternenhancer weights verify
```

```text
...
tiny-residual/my-private  ok
```

The lines that are cut (`...`) are the weights of the lock file, which print `not downloaded` until they are first used. The command exits with
status 1 if one weight is wrong. The weight can now be used by its id, and `lineage` reads its card:

```bash
patternenhancer infer --weight tiny-residual/my-private --input phantom.nii.gz --output out \
  --modality mri --task recon --dim 2d --device cpu
patternenhancer lineage tiny-residual/my-private
```

```text
out/phantom.nii.gz
tiny-residual/my-private  [scratch]  phantoms
```

`infer` also wrote `out/phantom.nii.gz.json`, with the weight id, its SHA-256 and licence, the trained and the requested setting, and
"research use only". Here `phantom.nii.gz` is a phantom volume that stands in for a first image estimate.

### Publish a weight: `weights push` (dry run)

`weights push` shows what would go to a Hugging Face repository. Without `--push` it uploads nothing, so it is safe to run first. This is the
only form shown here: the examples on this page never upload anything.

```bash
patternenhancer weights push tiny-residual/my-private --repo my-org/tiny-residual
```

```text
tiny-residual/my-private, SHA-256 02eb4c0fbaf4, licence CC0-1.0 -> https://huggingface.co/my-org/tiny-residual
  config.json  328 bytes
  README.md  594 bytes
  model.safetensors  3388 bytes
Nothing was uploaded. Check the licence and the terms of the training data, then add --push.
```

Before you add `--push` (which creates the repository as private and uploads the three files):

- The card must have a licence, or `--push` refuses. The licence of the weight follows the terms of the training data.
- Read the lines that begin "look at this before publishing": they name local paths found in `config.json` or the card.
- A weight trained on patient data must not be published unless you are allowed to do so; see [patient data](../patient-data.md).
- `HF_TOKEN` has to be set for the upload.

## The tests a contribution must pass

Run the fast tests of the files you touched, then the whole fast set before you submit:

```bash
python -m pytest tests/test_tiny_residual.py -q
python -m pytest -q -m "not gpu and not legacy and not slow"
```

What the suite checks, and so what your addition has to satisfy:

| You add | The tests that apply |
| --- | --- |
| An architecture | A test of your own, as above, in `tests/test_<topic>.py` (CPU, under 20 s; otherwise mark it `slow` or `gpu`). If it is a port, an equivalence test against the original code with the `legacy` fixture of `tests/conftest.py`: same state dict, same input, maximum difference below 1e-5. Its `paper` DOI, if it starts with `10.`, must be in `CITATION.cff` (`test_every_paper_doi_of_an_architecture_or_recipe_is_cited`) |
| A recipe | `tests/test_recipes.py` runs for every recipe: the head has only the keys `status`, `setting`, `paper`, `notes`; its status is one of `tested`, `reproduces-paper`, `experimental`; the architecture supports its setting; it builds at full size through `Engine`; its data section builds and gives an item; setting overrides written in its comments are complete. A `reproduces-paper` recipe must say "not run to the end yet" in its notes. A `tested` recipe needs an entry in `SHRINK` of that file (shrunk sizes): the test then trains it on a phantom and its loss must fall |
| A tested recipe | In addition, a shrunk example `docs/examples/<name>.yaml` and a tutorial that names it (`tests/test_docs.py`) |
| An operator | The adjoint test (`relative_adjoint_error` below 1e-4), as in `tests/test_physics_mri.py`, `test_physics_ct.py`, `test_physics_sr.py` |
| A pattern, noise, loss, data set | A small test of its own: seeded, deterministic, the shapes the operator expects (`tests/test_patterns.py`, `test_losses_sr.py`, `test_datasets.py`) |
| Anything that changes the registry | `python docs/generate.py`, then commit the generated pages: the [support matrix](../support-matrix.md), the recipe list and the CLI reference are compared with the code (`test_generated_pages_are_up_to_date`) |
| Documentation | Relative links and anchors resolve, every command in a `bash` block exists, no em dashes, every page is in the navigation of `mkdocs.yml` |

In the copy, with the example above, `python docs/generate.py` followed by the tests that apply to a new architecture and recipe gave:

```text
tests/test_tiny_residual.py                 5 tests: passed (the architecture, loss, operator, pattern and data set of this page)
tests/test_recipes.py   [tiny-residual-...]  4 tests: head and setting, builds at full size, data builds, overrides: passed
tests/test_docs.py      generated pages list only tested recipes, links of README.md, commands in code blocks, DOIs: passed
tests/test_docs.py      test_readme_says_what_it_has_to_say: FAILED
tests/test_docs.py      test_generated_pages_are_up_to_date: FAILED
13 passed, 2 failed
```

The two failures are:

- `test_readme_says_what_it_has_to_say`: the README table of commands must list every registered command, and the example command `hello`
  is not in it. For a real new command, add its row.
- `test_generated_pages_are_up_to_date`: a new command changes the command reference. Run `python docs/generate.py` and commit the page.

The suite does not run on a GPU by default. Tests marked `gpu` need CUDA (the cone-beam operator needs ASTRA), `legacy` needs the
original repositories (`PATTERNENHANCER_LEGACY`), and `slow` is more than about 20 s.
