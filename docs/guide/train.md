# Train a model from scratch

Research use only. Not a medical device.

This page explains `patternenhancer train`: how to pick a recipe, how to point it at your own data, how to change any option, what
the run writes to disk, and how to turn the result into a weight that `infer` can use. To adapt an existing weight instead of
starting from nothing, see [fine-tuning](finetune.md). For the loss functions see [losses](losses.md), and for training without
ground truth see [self-supervised training](self-supervised.md).

All examples use phantoms (random ellipses) and run in minutes. Progress bars and library warnings are left out of the output. A loss or a metric from a phantom run shows that a command works. It says
nothing about quality on real images.

## The shortest way

```bash
patternenhancer train --config reconresnet-2d-varden1d30 --output my-weight \
    --data.train='{type: slices, root: data/train, crop: 256}' \
    --data.val='{type: slices, root: data/val, crop: 256}'
```

`--config` is the name of a recipe (see [choosing a recipe](#choose-a-recipe)) or the path of a YAML file. `--output` is the
folder of the new weight. Everything else on the command line goes to LightningCLI and overrides the recipe. When the run ends,
`my-weight/` holds a weight that `patternenhancer infer --weight my-weight` can read.

The rest of this page builds a small, complete, runnable example in the [worked example](#worked-example-from-nifti-files-to-a-weight).

## What a training run does

1. It reads the recipe and your overrides, and builds the model (`ReconEngine`) and the data module (`ReconData`).
2. It builds the weight card before the first epoch. If the recipe has no `recipe.setting`, it stops at once. See
   [cards](../cards.md).
3. It trains with Lightning. If you gave a validation set, the best epoch by `val_loss` is kept.
4. It writes the weight folder. A run that produces a value that is not finite (NaN or infinity) writes no weight and stops
   with `the training diverged`.

The model, the simulation of measurements from your images, the loss and the optimiser are all options of one class,
`ReconEngine`. The data are options of `ReconData`. The recipe is a YAML file that sets both, plus the Lightning `trainer`.
The meaning of a setting, a card and a recipe is in [concepts](../concepts.md).

## Choose a recipe

A recipe is one YAML file for one setting (modality, task, sampling, pattern, ...). The full list, generated from the code, is
in the [recipe list](../recipes.md); the format is in the [recipe reference](../recipe-reference.md). Ask the command line for
the recipes that fit your task:

```bash
patternenhancer list --modality mri --task recon --sampling cartesian --pattern varden1d
```

```text
Ready weights (run `infer`):
  reconresnet/mri-recon-2d-varden1d05-ixit1guys-s60to90  [CC-BY-SA-4.0]
  ...
Fine-tunable weights, nearest setting first (run `finetune`):
  reconresnet/mri-recon-2d-uniform10-ds6mra  (distance 1)
  ...
Recipes (run `train`):
  ksp-reconresnet-paper  [reproduces-paper]
  reconresnet-paper-varden1d  [reproduces-paper]
  fourier-pdnet-2d-cartesian-complex  [tested]
  reconresnet-2d-varden1d30  [tested]
  dualspace-resnet-paper  [experimental]
Possible, untested architectures:
  densenet3d
  ...
```

(Shortened with `...`.) The block `Recipes (run train):` is the list for that setting, with the status of each. The blocks above it list
weights that you could use without training, and the nearest weights that you could fine-tune.

| Status | What it means | Use it when |
| --- | --- | --- |
| `tested` | The test suite trains it for a few steps on phantoms and the loss falls. It is the only status that counts as supported | You want a working start for your own data |
| `reproduces-paper` | Written to reproduce a published result, often with the paper's simulation without noise. Its notes say if the number has been reproduced | You want to compare with a paper |
| `experimental` | Anything else | You know what you are doing |

A recipe is also a starting point. Training on real data always needs your own `--data.train` and `--data.val`. Many
recipes train on phantoms or on a placeholder folder (`DATA/MRI/train`) until you replace the data. Copy a recipe, change what
you need, and give your copy to `--config`: see [a recipe of your own](#write-a-recipe-from-scratch).

!!! note
    The recipes under `docs/examples/` are the tested recipes with small sizes, for a first run in seconds on phantoms. Their
    `recipe:` head is unchanged, so the card of a weight trained with them names the full-size setting. Throw those weights
    away.

## Use your own data

The data of a recipe are two dataset configurations, `data.train` and `data.val`, and two loader options:

```yaml
data:
  train: {type: slices, root: data/train, crop: 256}
  val:   {type: slices, root: data/val,   crop: 256}
  batch_size: 4
  num_workers: 2
```

| Option of `data` | Default | Meaning |
| --- | --- | --- |
| `train` | none | Dataset configuration for training: `{type: <name>, ...}`. Needed |
| `val` | none | Dataset configuration for validation. Without it there is no `val_loss`, the last epoch is exported, and the weight card has no metrics |
| `batch_size` | `1` | Samples per batch |
| `num_workers` | `0` | Loader processes. With several, each keeps its own small volume cache |

### Dataset types

`type` is one of the names below. Every dataset gives items with the ground truth `x` (what the network should reproduce) and, if
the recipe has a `physics` operator, the engine simulates the measurements on the device. See the [batch contract](../contract.md#batch).

| `type` | Reads | Use it for |
| --- | --- | --- |
| `slices` | 2D slices along the first axis of volumes on disk | 2D training on NIfTI, DICOM series, NPY, MAT or HDF5 volumes |
| `patches` | random 3D patches of volumes on disk | 3D training |
| `pairs` | two folders, `input` and `gt`, with files of the same names | Inputs you made yourself (for example with another program) |
| `measurements` | HDF5 samples written by [`simulate`](simulate.md) | Training on stored measurements, also without ground truth |
| `fastmri` | fastMRI HDF5 files | Raw single or multi-coil k-space |
| `dynamic` | 3D+t series: time-point folders, 4D files, or synthetic deformations | Dynamic MRI ([tutorial](../tutorials/mri-dynamic-sr.md)) |
| `phantom` | nothing: random ellipses | Tests, tutorials, first runs |

The file formats and their axis order are described in [data formats](data-formats.md). In short, a volume is stored depth last in
NIfTI and read depth first, and `slices` cuts along that depth. A folder of 4 NIfTI volumes with 8 slices each gave 32 items.

### Options of `slices`, `patches` and `pairs`

These three read volumes and share most options.

| Option | Default | Meaning |
| --- | --- | --- |
| `root` | required | A folder (searched in all sub-folders for `.nii`, `.nii.gz`, `.npy`, `.mat`, `.h5`), a glob such as `data/*/` (it can match DICOM series folders), or one file |
| `split_csv` | none | CSV with the columns `train`, `val`, `test`. A file is used if one of the names in the column of `split` appears in its file name. A name written as `ixi-t1` refers to a split that ships with the package (`ixi-t1`, `ixi-t2`) |
| `split` | `"train"` | The column of `split_csv` to use |
| `input_root` | none | Folder with the initial image `x0` for each volume, same file names. Use `pairs` for the same thing with clearer names |
| `prior_root` | none | Folder with a second contrast of the same subjects, same file names and the same grid. The network gets it as an extra input channel, and `infer` takes it as `--prior`. Each prior volume is scaled by its own maximum |
| `units` | `"max"` | `max`: each volume is divided by its own maximum, so the truth is in [0, 1] (MRI). `hu`: leave Hounsfield units alone. `mu`: convert HU to attenuation in 1/mm (CT operators) |
| `augment` | `false` | Random flips along every axis, and quarter turns of square 2D images. All images of an item are changed in the same way, and the measurements are simulated afterwards. Use it in `train` only, not in `val` |
| `seed` | `0` | Added to the seed of every item. The item seed is a function of the file name, this seed and the item, never of the file list |
| `cache_size` | `4` | Volumes kept in memory per loader process |

Options of `slices` only:

| Option | Default | Meaning |
| --- | --- | --- |
| `slices` | none | `[first, last)`: only these slices |
| `mid_n` | none | Only the middle `mid_n` slices |
| `mid_per` | none | Only the middle fraction of the slices, for example `0.5` |
| `crop` | none | Centre crop or zero-pad every slice to this size (`256` or `[256, 256]`) |
| `size` | none | Resize every slice with bilinear interpolation to this size. The pixel spacing in the item is scaled accordingly |

Options of `patches` only:

| Option | Default | Meaning |
| --- | --- | --- |
| `patch_size` | `64` | One number or `[D, H, W]`. A volume that is smaller is zero-padded |
| `per_volume` | `8` | Random patches per volume and epoch. The corners are uniform; there is no bias towards the foreground |
| `fixed` | `false` | `true`: the same patches in every epoch. Use it for validation |

`pairs` takes `input`, `gt` and `mode` (`slices` or `patches`), and passes every other option to that dataset.

Examples, run on the folder of the worked example below:

```python
from patternenhancer.Engineering.datasets import build_dataset

build_dataset({"type": "slices", "root": "data/train"})
# 32 items, x: (1, 32, 32), meta: subject, slice, seed, x_max, spacing
build_dataset({"type": "slices", "root": "data/train", "mid_n": 4, "crop": 24})
# 16 items, x: (1, 24, 24), first slice index 2
build_dataset({"type": "slices", "root": "data/train", "slices": [2, 5], "size": 64})
# 12 items, x: (1, 64, 64), spacing [0.5, 0.5]
build_dataset({"type": "patches", "root": "data/train", "patch_size": [4, 16, 16], "per_volume": 3})
# 12 items, x: (1, 4, 16, 16), meta["origin"] = tensor([4, 2, 6])
build_dataset({"type": "slices", "root": "data/train", "prior_root": "data/train"})
# items have x and prior, both (1, 32, 32), and meta["prior_max"]
```

### How the files are chosen

- `root` must exist: a folder, a glob or a file.
- With `split_csv`, a name matches a file when it is not touched by other digits: `subj01` matches `subj01.nii.gz` but `1` does
  not match `subj11.nii.gz`. If nothing matches, you get `no files for ...`.
- With `input_root` or `prior_root`, every file of `root` needs a file with the same name (without extension) in the second
  folder, else `N ground-truth files without an input of the same name`. Both must have the same number of slices.
- The loader reads volumes in an order that keeps neighbours in the same volume, so that each volume is read from disk once per
  window of `cache_size` volumes. Slices are therefore not mixed across the whole data set in one epoch, only across a
  few volumes at a time.

### Intensity: `units` and `norm`

Two things set the scale of the data, and they act in this order.

1. The dataset (`units`). MRI volumes are divided by their own maximum, so the ground truth is in [0, 1]. That is the range the
   SSIM-type losses assume.
2. The engine (`model.norm`). It scales what the network sees.

| `model.norm` | What it does | Use it for |
| --- | --- | --- |
| `input` (default) | Divides the network input by the peak of the initial image `x0` and multiplies the output back. The truth is never changed | New work |
| `legacy` | The scaling of the NCC1701 code (`divbymaxvol`). The dataset has divided the volume by its maximum already, and the engine does not divide the truth again | The published weights and the paper recipes |
| `window` | `(x - low) / (high - low)` with a fixed `window: [low, high]` | CT in HU |
| `none` | Nothing | Data that are already scaled |

`window` must be given with `norm: window` and only then. Read the [limitations](../limitations.md#normalisation-legacy) before you
compare intensities across weights. For complex data see [complex normalisation](../complex-normalisation.md).

## Change any option

### On the command line

Every option of the recipe is an option of the command line. The section name is the prefix: `model.` for the engine, `data.`
for the data module, `trainer.` for Lightning.

```bash
patternenhancer train --config my-recipe.yaml --output w \
    --trainer.max_epochs=20 --model.lr=0.0003 --data.batch_size=4 --model.arch_args.res_blocks=2
```

A whole dictionary is replaced when you give it as one value, and a single key changes when you give its path:

```bash
--data.train='{type: slices, root: data/train, crop: 256}'   # the whole dataset configuration
--data.train.root=data/other                                  # one key of it
--data.val=null                                               # no validation
```

Command-line values are read as YAML, so quote values that contain braces or spaces.

### With a YAML file

`--config` takes one file. To change a recipe without copying it, write a small file that names its `base`. The base is read
first, and your file overrides it, key by key inside `model` and `data`:

```yaml
# derived.yaml, next to my-recipe.yaml
recipe:
  status: experimental
  base: my-recipe.yaml          # a file, relative to this one
  setting: {modality: mri, task: recon, dim: 2d, sampling: cartesian, pattern: varden1d,
            domain: image, dtype: real, coils: single, params: {fraction: 0.3}}
model:
  lr: 0.01
trainer:
  max_epochs: 1
```

```bash
patternenhancer train --config derived.yaml --output derived
```

```text
`Trainer.fit` stopped: `max_epochs=1` reached.
reconresnet/derived: derived
```

The base must be a file path, not the name of a recipe. Copy the recipe you want to start from (`executors/<Task>/recipes/`) next
to your file.

### See what will run

`--print_config` prints the fully resolved configuration and does not train. It still needs `--output`, because the command checks
its arguments first.

```bash
patternenhancer train --config my-recipe.yaml --output w2 --print_config
```

```text
seed_everything: 1701
trainer:
  accelerator: cpu
  precision: 32
  max_epochs: 3
  ...
  default_root_dir: <full path of w2>/run
model:
  arch: reconresnet
  arch_args:
    res_blocks: 1
    starting_nfeatures: 4
  physics:
    type: cartesian
    img_size:
    - 32
    - 32
  pattern:
    type: varden1d
    fraction: 0.3
  noise:
    type: gaussian
    snr_db: 25
  fine: 2.0
  legacy: false
  loss: l1
  lr: 0.001
  optimiser: Adam
  optimiser_args: null
  scheduler: null
  norm: input
  ...
data:
  train:
    type: slices
    root: data/train
  val:
    type: slices
    root: data/val
  batch_size: 8
  num_workers: 0
recipe:
  status: experimental
  ...
optimizer: null
lr_scheduler: null
```

Nothing is written to `w2`. The keys `optimizer` and `lr_scheduler` (American spelling) come from LightningCLI and have no
effect: the engine builds its own optimiser from `model.optimiser`, `model.lr` and `model.scheduler`.

!!! note
    Every command prints a Lightning warning that `args` and `sys.argv` were both given to LightningCLI. It is harmless.

### When you change the simulation

If you change `model.physics` or `model.pattern` on the command line, the card would describe a setting that was not trained.
`train` stops, before the first epoch:

```text
ValueError: --model.pattern.fraction=0.2 is not what the recipe's setting says, and the card would be wrong: describe the new
setting too, with --recipe='{"setting": {...}}'
```

Give the new setting as well. Giving only `params` changes those parameters of the recipe's setting (here the fraction 0.4, because
`varden1d` cannot reach 0.2 on this recipe, see the [errors](#errors-and-what-to-do)):

```bash
patternenhancer train --config my-recipe.yaml --output rcheck --model.pattern.fraction=0.4 \
    --recipe='{"setting": {"params": {"fraction": 0.4}}}'
```

The card of the new weight then has `setting: {modality: mri, ..., params: {fraction: 0.4}}`; the other axes come from the recipe.

If the dictionary has any other key than `params`, it is taken as the whole setting. A recipe file that carries its own
`recipe:` head, with the setting you want, needs no `--recipe`.

## Options of the engine

These are the options of `model:`. Defaults are those of the code. The architectures and their `arch_args` are in
[models](models.md), the operators, patterns and noise in [operators](operators.md) and [simulate](simulate.md).

| Option | Default | Meaning |
| --- | --- | --- |
| `arch` | required | Architecture name (see [model zoo](../model-zoo.md)) |
| `arch_args` | `{}` | Arguments of the architecture. Only the keys it knows |
| `physics` | none | The measurement operator, `{type: ..., ...}`. Without it the data are plain image pairs |
| `pattern` | none | Sampling pattern drawn for every sample and epoch. `{type: motion, ...}` selects the motion simulator, which needs no `physics` |
| `noise` | none | `{type: gaussian, snr_db: 25}`, `{type: ct, I0: ...}`, ... |
| `fine` | `2.0` | CT and image-space super-resolution: simulate from a grid this many times finer, so that the training data do not come from the model's own grid. Fourier operators ignore it |
| `legacy` | `false` | Same operator, no noise. For reproducing papers only |
| `phase`, `coils` | none | A synthetic smooth phase for magnitude data, and simulated coil maps |
| `loss` | `l1` | A name or `{type: ..., ...}`. See [losses](losses.md) |
| `lr` | `1e-4` | Learning rate |
| `optimiser` | `Adam` | Name of any class in `torch.optim` |
| `optimiser_args` | none | Further arguments, for example `{eps: 1.0e-9}` or `{weight_decay: 0.01}` |
| `scheduler` | none | `{type: <class of torch.optim.lr_scheduler>, ...}`. Stepped once per epoch. It gets `val_loss` as the monitored value, which `ReduceLROnPlateau` needs |
| `norm`, `window` | `input`, none | See [above](#intensity-units-and-norm) |
| `representation` | `magnitude` | What the network sees of a complex image: `magnitude`, `channels` (real and imaginary parts as two channels) or `complex`. The truth takes the form of the network's output |
| `dc` | none | Data consistency after the network, at test time only. See [below](#data-consistency) |
| `self_supervised` | none | Training without ground truth. See [self-supervised training](self-supervised.md) |
| `init` | none | `xavier`: re-initialise every convolution (Xavier uniform, zero bias). Without it the network keeps its own initialisation |

The pixel size of CT images must match `physics.pixel_spacing`. Training warns once if they differ by more than 5 %.

### Optimiser and scheduler

```yaml
model:
  lr: 1.0e-4
  optimiser: AdamW
  optimiser_args: {weight_decay: 0.01}
  scheduler: {type: StepLR, step_size: 50, gamma: 0.1}
```

A scheduler such as
`{type: ReduceLROnPlateau, patience: 3}` (used by the Beyond Nyquist recipes) needs a validation set.

### Data consistency

`model.dc` is `null`, `hard` or `soft`. It is applied to the network output at test time, and only when the measurements `y`
exist. Training and validation never use it. It is stored in the weight's `config.json`, and `infer --dc hard|soft` sets it for
one run.

| Value | Operation | Operators |
| --- | --- | --- |
| `hard` | Keep the network's estimate only where nothing was measured. The measured samples are put back as they are, with their noise | MRI operators (Cartesian, radial). A CT operator raises `hard data consistency is not defined ...; use soft` |
| `soft` | The image closest to the output that also fits the measurements: the minimiser over `x` of `1/2 * norm(A x - y)^2 + 1/2 * norm(x - out)^2` (a proximal step with `gamma = 1`) | Any linear operator |

With the weight of the worked example below (a 3-epoch phantom network, so the numbers are only for orientation), on the simulated
file `sim/subj05.h5`:

```bash
patternenhancer infer --weight my-weight --input sim/subj05.h5 --dc soft --output rec_soft.nii.gz
patternenhancer infer --weight my-weight --input sim/subj05.h5 --dc hard --output rec_hard.nii.gz
```

| `dc` | SSIM | PSNR (dB) |
| --- | --- | --- |
| none | 0.288 | 13.59 |
| `soft` | 0.480 | 15.78 |
| `hard` | 0.543 | 17.05 |

The measurements of that file have noise (25 dB). On this phantom `hard` scored higher. The [Cartesian tutorial](../tutorials/mri-cartesian.md)
reports the opposite for a perfect network on IXI slices at 25 dB: `hard` puts the noise of the measurements back into the image. Test
both on your own data. Data consistency needs raw data: `infer --dc` on a file without measurements stops with `--dc needs raw data
that this weight can use, and <file> has none`.

## Run the training

### Output folder

`--output w` makes the folder `w`. The same command continues an interrupted run. A folder with `model.safetensors` is a
finished weight: `train` refuses to touch it.

```text
my-weight/
  model.safetensors        the weights (best validation loss, or the last epoch without validation)
  config.json              the arguments of ReconEngine: enough to rebuild the network
  README.md                the weight card (YAML front matter): id, arch, setting, data, metrics, recipe, commit, sha256, method
  run/
    card.json              what the run was made of (used to refuse a resume of something else)
    checkpoints/
      epoch=2-step=12.ckpt best checkpoint by val_loss (or the latest one without validation)
      last.ckpt            the state to resume from: weights, optimiser, scheduler, epoch
    lightning_logs/
      version_0/           TensorBoard events, config.yaml (the resolved configuration), hparams.yaml
```

The card of the example, shortened:

```text
patternenhancer:
  id: reconresnet/my-weight
  arch: reconresnet
  setting: {modality: mri, task: recon, dim: 2d, sampling: cartesian, pattern: varden1d, ...}
  data: slices(root=train)
  metrics: {val_loss: 0.173839}
  recipe: my-recipe
  commit: 260e9aebadef-dirty
  sha256: 151d6aff...
  method: scratch
```

The id is `<architecture>/<name of the output folder>`. The card keeps only the last part of the data folder. `commit` is the
git commit of the code, or empty when the code is not in a git checkout. A weight trained from scratch has no licence until you
write one: check the terms of your data first ([licensing](../licensing.md), [weights](../weights.md)).

The checkpoints in `run/` contain the network only. The operator's buffers belong to the last batch and are not saved.

### Logs and metrics

The default logger is TensorBoard, in `run/lightning_logs/`. Open it with `tensorboard --logdir my-weight/run/lightning_logs`.
To write a CSV file instead, use Lightning's own option:

```bash
--trainer.logger=CSVLogger --trainer.logger.save_dir=logs
```

which gave `logs/lightning_logs/version_0/metrics.csv`:

```text
epoch,step,train_loss,val_loss,val_ssim
0,1,,0.24651116132736206,0.13384267687797546
1,3,,0.2288839966058731,0.1687268614768982
```

`train_loss` is written every `trainer.log_every_n_steps` steps (default 50), so a short run may have none. The metrics are:

| Name | When | Meaning |
| --- | --- | --- |
| `train_loss` | every logged step | The loss of the recipe on the batch |
| `val_loss` | every epoch, with `data.val` | The same loss on the validation set. It chooses the best epoch, and it is on the card |
| `val_ssim` | every epoch, with `data.val`, if the image sides are at least 11 | SSIM of the magnitude, with the data range set to the maximum of the truth. For information; it does not choose anything |

With `self_supervised` the card's `val_loss` is the self-supervised loss: it is not comparable with the `val_loss` of a supervised
run.

`--trainer.logger=false` turns the logger off, as in the shrunk recipes of `docs/examples/`.

### Early stopping, clipping and other Lightning options

There is no early stopping by default: the run goes to `max_epochs`. Lightning's callbacks work as usual:

```bash
patternenhancer train --config my-recipe.yaml --output es --trainer.max_epochs=200 \
    --trainer.callbacks+=EarlyStopping --trainer.callbacks.monitor=val_loss --trainer.callbacks.patience=3 \
    --trainer.gradient_clip_val=1.0
```

On phantoms this stopped after 45 of the 200 epochs (the run also had `--trainer.limit_train_batches=2`, a StepLR scheduler and
`--data.num_workers=2`) and wrote the weight of the best epoch. The default checkpoint callback
stays in place; yours is added to it.

Other options that are often useful: `--trainer.limit_train_batches=N` (a quick test), `--trainer.accumulate_grad_batches=N`,
`--trainer.deterministic=true`, `--trainer.max_time=DD:HH:MM:SS`. See the
[Lightning Trainer documentation](https://lightning.ai/docs/pytorch/stable/common/trainer.html) for the full list.

### Resume

If a run dies (a job limit, a crash, `Ctrl-C`), give the same command again. The engine finds `run/checkpoints/last.ckpt` and
continues from it, with the optimiser and the scheduler. Example: a run was killed
after some minutes. Its folder has no `model.safetensors`, but:

```text
before the kill: last.ckpt has epoch 65 and global_step 264 (4 steps per epoch, so 66 epochs were done)
```

```bash
patternenhancer train --config my-recipe.yaml --output rs --trainer.max_epochs=67
```

```text
Restoring states from the checkpoint path at <output>/run/checkpoints/last.ckpt
Restored all states from the checkpoint at <output>/run/checkpoints/last.ckpt
`Trainer.fit` stopped: `max_epochs=67` reached.
```

```text
after: global_step 268 (one more epoch); model.safetensors, config.json and README.md now exist
```

`epoch=N-step=M.ckpt` in `run/checkpoints/` is the best epoch by `val_loss`; `last.ckpt` is the state to resume from. The weight
is exported from the best one, so a weight can come from an epoch before the last.

Rules:

- The resume only happens for the same recipe, setting, data (the full `data.train` configuration), parent and method. If
  `run/card.json` says otherwise, the command stops with `holds an interrupted run of something else ... choose another output`.
  Other options (the learning rate, the number of epochs) are not compared.
- `trainer.max_epochs` counts all epochs, including those already done. If it is lower than the epoch in `last.ckpt`, Lightning
  stops with `MisconfigurationException: You restored a checkpoint with current_epoch=1769, but you have set
  Trainer(max_epochs=1432)`. Raise it.
- A finished weight is never overwritten:

```text
FileExistsError: my-weight already holds a finished weight
```

On a cluster, [`patternenhancer launch`](launch.md) submits the same command again and again until it finishes.

### Mixed precision and GPUs

The recipes for real data set `trainer: {precision: 16-mixed, accelerator: auto, devices: 1}`. On one V100 (a GPU of 32 GB) this
worked on the small example:

```bash
patternenhancer train --config my-recipe.yaml --output g_amp --trainer.max_epochs=2 \
    --trainer.accelerator=gpu --trainer.precision=16-mixed
```

Losses are always computed in full precision (autocast is switched off inside them), because the variance terms of SSIM vanish in
half precision. The complex recipe (`fourier-pdnet-2d-cartesian-complex`) uses `precision: 32`. A GPU run does not give bit-identical results to a CPU run, and half precision changes the numbers again.

Several GPUs: use Lightning's options (`--trainer.devices=2 --trainer.strategy=ddp`). Training on two GPUs of one node with SLURM has been tested, see [launch](launch.md). The code writes the weight on the first process only and waits for the others, and `batch_size` is per process.

### Seeds and reproducibility

- `seed_everything` is `1701` unless you set `--seed_everything=N`. It seeds the initial weights and the order of the data.
- Masks, noise, phases and coil maps are drawn from a seed that depends on the sample's own seed and the epoch: a new draw in
  every training epoch, and always the same draw in validation. Random patches follow the same rule (use `fixed: true` for validation).
- The seed of a sample depends on its file name and on the dataset's `seed`, never on how many files are in the folder.

On the CPU, two runs with the same command gave the same `sha256` on their cards, and `--seed_everything=5` gave another:

```text
s_a (default seed)       sha256: 26ec4321de58...
s_b (default seed)       sha256: 26ec4321de58...
s_5 (--seed_everything=5) sha256: 9b8c72d5a638...
```

A GPU run may not repeat bit by bit. `--trainer.deterministic=true` asks Lightning and PyTorch for it.

## Worked example from NIfTI files to a weight

This is the whole path on phantoms, from files on disk to an image reconstructed by your own weight. Replace the folders by your
own volumes for real work.

**1. Make a folder of NIfTI volumes** (four for training, two for validation, each 8 slices of 32 x 32), with the `Phantom` class:

```python
from pathlib import Path
import nibabel as nib, numpy as np, torch
from patternenhancer.Engineering.datasets.phantom import Phantom

for i in range(1, 7):
    phantoms = Phantom((32, 32), length=8, seed=i)
    volume = torch.stack([phantoms[k]["x"][0] for k in range(8)]).numpy()      # (depth, H, W)
    folder = Path("data/train" if i <= 4 else "data/val")
    folder.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(volume.transpose(1, 2, 0).astype("float32"), np.eye(4)), folder / f"subj{i:02d}.nii.gz")
```

```text
data/train/subj01.nii.gz ... subj04.nii.gz
data/val/subj05.nii.gz, subj06.nii.gz
```

**2. Write the recipe** (see [below](#write-a-recipe-from-scratch) for each line) and save it as `my-recipe.yaml`:

```yaml
recipe:
  status: experimental
  setting: {modality: mri, task: recon, dim: 2d, sampling: cartesian, pattern: varden1d, domain: image,
            dtype: real, coils: single, params: {fraction: 0.3}}
model:
  arch: reconresnet
  arch_args: {res_blocks: 1, starting_nfeatures: 4}
  physics: {type: cartesian, img_size: [32, 32]}
  pattern: {type: varden1d, fraction: 0.3}
  noise: {type: gaussian, snr_db: 25}
  loss: l1
  lr: 1.0e-3
  norm: input
data:
  train: {type: slices, root: data/train}
  val: {type: slices, root: data/val}
  batch_size: 8
trainer:
  max_epochs: 3
  accelerator: cpu
  precision: 32
  enable_progress_bar: false
```

**3. Train:**

```bash
patternenhancer train --config my-recipe.yaml --output my-weight
```

```text
...
┃   ┃ Name      ┃ Type        ┃ Params ┃ Mode  ┃ FLOPs ┃
│ 0 │ net       │ ReconResNet │  8.0 K │ train │     0 │
│ 1 │ simulator │ Simulator   │      0 │ train │     0 │
│ 2 │ loss      │ L1Loss      │      0 │ train │     0 │
...
`Trainer.fit` stopped: `max_epochs=3` reached.
reconresnet/my-weight: my-weight
```

The card says `val_loss: 0.173839`. A real run takes more epochs, larger images and a larger network: the paper recipes use 50 to
250 epochs.

**4. Simulate measurements from a validation volume**, so that the weight sees what it was trained on, and reconstruct them:

```bash
patternenhancer simulate --config my-recipe.yaml --input data/val/subj05.nii.gz --output sim
patternenhancer infer --weight my-weight --input sim/subj05.h5 --output rec.nii.gz
patternenhancer evaluate --pred rec.nii.gz --gt data/val/subj05.nii.gz --output ev
```

```text
sim/subj05.h5
rec.nii.gz
 by group metric  n_subjects      mean  sd    median       q25       q75
all   all   ssim           1  0.288037 NaN  0.288037  0.288037  0.288037
all   all   psnr           1 13.586230 NaN 13.586230 13.586230 13.586230
all   all   rmse           1  0.209261 NaN  0.209261  0.209261  0.209261
all   all  nrmse           1  0.209261 NaN  0.209261  0.209261  0.209261
```

These numbers are from a phantom, a 3-epoch run and a network with 8 000 parameters: they show that the chain works, nothing
more. `rec.nii.gz.json` records the version, the weight id and hash, the trained setting, and `"use": "research use only"`.
See [infer](infer.md), [evaluate](evaluate.md) and [simulate](simulate.md).

**5. Use the weight.** It is a folder. Give its path to `--weight`, or put the folder that holds it on
`PATTERNENHANCER_WEIGHTS_PATH` and use its id (`reconresnet/my-weight`). To adapt it to other data, see [fine-tuning](finetune.md).

## Write a recipe from scratch

The recipe above is complete. Each part:

| Part | What you must decide |
| --- | --- |
| `recipe.setting` | The task in the axes of the registry: `modality` (`mri`, `ct`), `task` (`recon`, `sr`, `denoise`, `moco`), `dim`, `sampling`, `pattern`, `domain`, `dtype`, `coils`, and `params` for numbers such as `fraction`. It is copied to the weight card, and `list` and `infer` use it. Axis values are checked: a wrong one stops the run |
| `recipe.status` | `tested`, `reproduces-paper` or `experimental`. Use `experimental` for your own |
| `model.arch`, `model.arch_args` | The network: see [models](models.md) |
| `model.physics`, `model.pattern`, `model.noise` | How measurements are simulated from your images each epoch. Without `physics` the data must already be pairs of input and truth (`pairs`) |
| `model.loss`, `lr`, `norm` | See [losses](losses.md) and [above](#intensity-units-and-norm) |
| `data` | Your folders |
| `trainer` | Epochs, device and precision. Any option of Lightning's `Trainer` |

Two errors you may meet:

```text
ValueError: the card needs the task: give the config a head `recipe: {status: ..., setting: ...}`
```

Your file has no `recipe.setting`. And

```text
ValueError: the parent does not fit; ...
```

is a fine-tuning error: see [fine-tuning](finetune.md#adapt-a-parent-that-is-not-exactly-the-same-network).

The head can also carry `paper` (a DOI) and `notes` (text). LightningCLI rejects unknown keys inside `model` and `data`, so a typo
stops the run at the start with a message that names the key.

## Errors and what to do

| Message | Cause and remedy |
| --- | --- |
| `no recipe 'x'; known: ...` | `--config` is neither a file nor a recipe name. Check the spelling, or give the path |
| `the following arguments are required: --output` | Also for `--print_config` |
| `... already holds a finished weight` | Choose a new `--output`, or delete the folder |
| `... holds an interrupted run of something else` | The recipe, setting, data, parent or method changed since the interrupted run. Use a new `--output` |
| `You restored a checkpoint with current_epoch=..., but you have set Trainer(max_epochs=...)` | Raise `--trainer.max_epochs` |
| `... is not what the recipe's setting says, and the card would be wrong` | Add `--recipe='{"setting": {...}}'` |
| `data/none does not exist` | Wrong `root` |
| `no reader for ...; known formats: ...` | Unknown file format |
| `no files for ... in split ...` | No file name contains a name of that column of `split_csv` |
| `the fully sampled centre alone is 25.00% of k-space, more than the 20.00% asked for` | The pattern cannot reach that fraction (seen with `varden1d` and `fraction=0.2`). Ask for more |
| `the training diverged, ... is not finite: no weight was written` | Lower `model.lr`, add `--trainer.gradient_clip_val=1.0`, or check the data scale (`units`, `norm`) |
| `...; this dataset needs 3D volumes` | `slices` and `patches` read files with three axes. The file has another number of axes |
| `OSError: [Errno 16] Device or resource busy ... pymp-...` at the end of a run with `num_workers=2` | Python cannot clean up its temporary folder on a network file system. The weight has been written. Put `TMPDIR` on a local disk |

## Limits

- One class trains everything. A network that needs its own training loop is not supported without code: see
  [extending](extending.md).
- Not tested: training on several nodes, and `bf16-mixed`.
- A recipe with `status: tested` has been trained for a few steps on phantoms, not to the end. The only recipes that
  were trained to a paper's result are the ones whose notes say so.
- The shrunk examples write cards that name the full-size setting. Treat their weights as throw-away.
- Complete lists of options: [CLI reference](../cli-reference.md), [recipe reference](../recipe-reference.md), [configuration](../configuration.md).
