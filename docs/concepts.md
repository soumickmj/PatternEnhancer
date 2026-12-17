# Concepts

This page explains the words that all other pages use. Read it once; it makes the rest shorter.

## The problem

A scanner measures `y = A(x) + noise`. `x` is the image and `A` is the **operator**: a Fourier transform with missing lines for
MRI, projections for CT, blurring and downsampling for super-resolution. When too little is measured, the direct reconstruction
`x0` shows artefacts, noise or low resolution. A network turns `x0`, and for some models also `y`, into an estimate of `x`.

```text
image x -- A, noise --> measurement y -- direct reconstruction --> initial image x0 -- network --> output
                              |                                                           ^
                              +---------- only for models that use the physics -----------+
```

Super-resolution is handled in the same way. There `y` is a low-resolution image.

## The five building blocks

| Word | What it is | Where it lives | More |
| --- | --- | --- | --- |
| **Setting** | What a model is for: modality, task, dimensions, sampling, ... | On every recipe and weight | Below |
| **Architecture** | A network, with a statement of what it supports | `Bridge/WarpDrives/` | [Models](guide/models.md) |
| **Operator** | The physics `A` with its adjoint | `Engineering/physics/` | [Operators](guide/operators.md) |
| **Recipe** | A YAML file with a complete training configuration for one setting | `executors/*/recipes/` | [Recipe list](recipes.md) |
| **Weight** | A trained model: a folder with parameters, configuration and a card | Hugging Face, the cache, your folders | [Model zoo](model-zoo.md) |

Together they form the **registry**. Commands look things up in it by name, so no command needs to know a model in advance.

## Setting

A setting has eight axes. An axis that you leave out of a question means "any".

| Axis | Examples | Meaning |
| --- | --- | --- |
| `modality` | `mri`, `ct` | Kind of scanner |
| `task` | `recon`, `sr`, `denoise`, `moco` | Reconstruction, super-resolution, denoising, motion correction |
| `dim` | `2d`, `3d`, `3d+t` | Slices, volumes, time series |
| `sampling` | `cartesian`, `radial`, `fan`, `image` | How the raw data are sampled. `image`: the measurement is itself an image |
| `pattern` | `varden1d`, `golden-angle`, `sparse-view` | Which samples are kept, or how the image is degraded |
| `domain` | `image`, `kspace`, `sinogram`, `dual` | Where the network works |
| `dtype` | `real`, `complex` | Number type of the network |
| `coils` | `single`, `multi` | Receive coils of the data |

Free parameters such as `fraction=0.3` or `spokes=30` complete it. All values are in [weight and data cards](cards.md#setting).

```bash
patternenhancer list --modality mri --task recon --sampling radial
```

`list` answers in four groups: weights that are **ready** for the setting (use `infer`), weights of a **near** setting (use
`finetune`), **recipes** (use `train`), and architectures that could do it but have no recipe.

`infer` refuses a weight that was trained for another setting than the one you state. `--force` switches this protection off.

## Recipe

A recipe holds the setting, the architecture, the operator, the sampling pattern, the noise, the loss, the optimiser, the data and
the trainer options. You can change any of them on the command line, or copy the file and edit it.

Only recipes with the status `tested` are supported: the test suite trains them for a few steps on phantoms. That shows that they
work, not how good the result is after a full training. See the [recipe reference](recipe-reference.md).

## Weight

```text
my-weight/
    model.safetensors   parameters (no pickled code)
    config.json         how to rebuild the model and its operator
    README.md           the card: setting, data, licence, SHA-256, parent
```

The hash is checked when a weight is looked up. A fine-tuned weight names its parent, so `patternenhancer lineage` can print the
whole history. Each weight has its own [licence](licensing.md), which follows from its training data.

You can name a weight by its id (`reconresnet/mri-recon-2d-varden1d30-ixit1hh`), by a folder, or by a Hugging Face address. If it is
not on your disk, it is downloaded at its first use. See [weights](weights.md).

## Simulation and the inverse crime

Most training pairs are made in software: take a fully sampled image, apply `A`, add noise. If the same discrete operator makes the
data and reconstructs them, without noise, the problem becomes unrealistically easy. This is called the **inverse crime**.

Recipes can add noise (`noise`) and make the data on a finer grid than the reconstruction (`fine`). The recipes marked
`reproduces-paper` keep the original simulation, so that published numbers can be compared. See [simulate](guide/simulate.md).

## Three usual ways to work

**You have images and want a result.**

1. `patternenhancer list` with your setting.
2. `patternenhancer infer` with a weight that is ready.
3. `patternenhancer evaluate` if you have a reference image.

**You want to train on your data.**

1. `patternenhancer list` to find a tested recipe.
2. `patternenhancer train` with your data folders.
3. `patternenhancer infer` and `patternenhancer evaluate` on subjects that were not used for training.

**No weight fits exactly.**

1. `patternenhancer list` shows the nearest weights.
2. `patternenhancer finetune` adapts one, for example with LoRA.
3. `patternenhancer evaluate` with `--compare` tests it against its parent.

## Folder names

The names come from Star Trek, as in NCC1701.

| Folder | Content |
| --- | --- |
| `Bridge/` | Command line, engines, registry; the networks are in `Bridge/WarpDrives/` |
| `Engineering/` | Operators, simulation, data sets and file formats, losses, metrics, fine-tuning methods |
| `executors/` | Recipes, by task |
| `TenForward/` | Evaluation, profiling, explanation |
| `Viewscreen/` | Browser interface |
| `Shuttlebay/` | Job scripts for clusters |
| `Transporter/` | Conversion of old checkpoints |
| `Cargo/` | Lock file of the weights, stored masks, trajectories and geometries |
