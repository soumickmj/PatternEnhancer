# Training without ground truth

Research use only. Not a medical device.

This page explains how to train, or fine-tune, a network on measurements alone, when no clean reference image exists. The package
has two methods, chosen with `model.self_supervised`: SSDU (self-supervision via data undersampling) for MRI operators with a
sampling mask, and Noise2Inverse for CT operators with view angles. Both hide part of the measurements from the network and judge
its output against the hidden part, so the network cannot learn the noise. The page says which operators work, how the measurements
are split, every option, how to run it from scratch and as a fine-tuning method, and what the limits are.

Everything below was run on small phantoms. The losses show that the training runs. They are
not measures of image quality.

## The shortest way

Fine-tune a weight on measurements, with the method that fits the operator of the recipe (`my-ssdu.yaml` and `adapt.yaml` are
written in [example 2](#example-2-self-supervised-fine-tuning); a weight with magnitude output needs the adapt file):

```bash
patternenhancer finetune --weight my-weight --config my-ssdu.yaml --method self-supervised \
    --adapt adapt.yaml --output ft_ssl
```

Or train from scratch, by adding `self_supervised` to the model of a recipe:

```bash
patternenhancer train --config my-ssdu.yaml --output ssdu_scratch
```

The rest of the page builds both examples step by step.

## How it works

An ordinary (supervised) run simulates measurements from your images and compares the output with the image. Here the
comparison is with measurements that the network did not see:

1. The measurements `y` of a sample (k-space or a sinogram) are split into two disjoint parts, using the seed of the sample.
2. The network reconstructs an image from the first part only.
3. The operator is applied to the output, and the result is compared with the second part, which the network never saw.

At test time (`infer`) all measurements are used. Auxiliary outputs of a network (deep supervision) are not trained. When
`self_supervised` is set, `model.loss` is not used for training.

| | SSDU | Noise2Inverse |
| --- | --- | --- |
| Reference | Yaman et al., Magn Reson Med 2020, [10.1002/mrm.28378](https://doi.org/10.1002/mrm.28378) | Hendriksen et al., IEEE Trans Comput Imaging 2020, [10.1109/TCI.2020.3019647](https://doi.org/10.1109/TCI.2020.3019647) |
| Operators | those with a sampling `mask` | those with view `angles` |
| What is split | the sampled k-space points | the views (projection angles) |
| Input | the points kept for the input | a reconstruction from all views but one subset |
| Compared with | the held-out k-space points, after the operator is applied to the output | a reconstruction from the left-out subset |
| Loss | relative L1 plus relative L2 error of the k-space | mean squared error, in the network's units |
| Network output | must be complex | any |

## Which operators work

The option `type: auto` chooses the method from the operator's per-sample parameters: Noise2Inverse if the operator has `angles`,
otherwise SSDU if it has a `mask`, otherwise it stops. For every operator:

| Operator (`physics.type`) | Per-sample parameters | `auto` chooses | Tested on a phantom |
| --- | --- | --- | --- |
| `cartesian`, `cartesian3d` | `mask` | `ssdu` | `cartesian` |
| `multicoil` | `mask`, `coil_maps` | `ssdu` | yes |
| `stack-of-stars` | `om`, `mask` | `ssdu` | yes |
| `ct-parallel` | `angles` | `noise2inverse` | yes |
| `ct-fan` | `angles` | `noise2inverse` | yes |
| `ct-cone`, `radial-sinogram` | `angles` | `noise2inverse` | no |
| `nufft` (radial, spiral MRI) | `om`, `coil_maps` | none: error | not supported |
| `identity`, `one-of`, `sr-image`, `sr-kspace`, `sr-ct`, `sr-ct-fourier` | none | none: error | not supported |

For an operator that `auto` rejects:

```text
ValueError: no self-supervised method fits this operator: it has neither view angles nor a mask
```

You can still name a method by hand (`type: ssdu` or `type: noise2inverse`), but only if the operator really has a `mask` or
`angles`; otherwise the call fails when it reads them. The radial and spiral recipes (`nufft`), the super-resolution operators and
the dynamic recipes are outside what this page covers.

## Options

```yaml
model:
  self_supervised: {type: ssdu, fraction: 0.4, centre: 4}
```

| `type` | Option | Default | Meaning |
| --- | --- | --- | --- |
| `ssdu` | `fraction` | `0.4` | Share of the sampled points that are held out for the loss. Between 0 and 1, both excluded |
| `ssdu` | `centre` | `4` | Side of the central block (`centre` points in every dimension) that always stays in the input |
| `noise2inverse` | `splits` | `2` | Number of interleaved subsets of views. At least 2 |
| `auto` | none | | Chooses `noise2inverse` or `ssdu` as in the table |

Errors from the options:

```text
ValueError: fraction=1.5 is not between 0 and 1
ValueError: splits=1 is less than 2
ValueError: 3 views cannot be split into 4 subsets
```

## SSDU

SSDU applies to any operator with a `mask`. For one sample:

1. Draw a random number for every position of the mask. A point that is sampled and has a number below `fraction` is held out.
   About `fraction` of the sampled points are held out (on two 32 x 32 slices with 512 sampled points, 193 were held out: 0.38). The
   numbers come from the seed of the sample, so the same sample gets the same split in the same epoch, and a new split in
   the next epoch.
2. The central `centre` points of every dimension (4 by default) always go to the input: their random numbers are set above any `fraction`.
3. All coils of a sample share one split.
4. The network gets `y` at the kept points only, and the initial image made from them.
5. The loss compares the operator applied to the network's output with `y` at the held-out points. It is the relative L1 error
   plus the square root of the relative squared L2 error, averaged over the batch.

The comparison is in k-space, so the output needs a phase. Give the network complex output: `representation: channels` with two
output channels (real and imaginary), or `representation: complex` with a network that returns a complex image. A magnitude
network stops with:

```text
ValueError: ssdu compares k-space, which needs the phase of the image: use representation 'channels' (two output channels) or 'complex' with a network that returns a complex image
```

Magnitude images from a file have no phase. When the engine simulates the measurements itself, it can give the images a smooth
synthetic phase (`phase: {}`). In the example below `simulate` does this once, and the training reads the stored measurements.
With data that are complex on disk you do not need `phase`. See
[complex normalisation](../complex-normalisation.md).

## Noise2Inverse

Noise2Inverse applies to any operator with `angles`. The views are dealt out to `splits` interleaved subsets (view `i` goes to
subset `i modulo splits`). The seed of the first sample of the batch picks the subset to leave out for the whole batch. The input
is the operator's initial image (`init`) made from the views of all other subsets. The target is the initial image made from the
left-out subset. The loss is the mean squared error in the network's units, because with another loss the
noise of the target would no longer average out. The network output can be real, as in the CT recipes.

## Example 1: SSDU from scratch

No ground truth means files that hold measurements only. Here they are made with `simulate`, and the
ground truth is then removed from the files. The data are the six phantom volumes of the [train page](train.md#worked-example-from-nifti-files-to-a-weight).

**1. The recipe.** `my-ssdu.yaml` is the recipe of the train page, with a complex network (two channels in, two out, a linear
head), a synthetic phase and `self_supervised`:

```yaml
recipe:
  status: experimental
  setting: {modality: mri, task: recon, dim: 2d, sampling: cartesian, pattern: varden1d, domain: image,
            dtype: complex, coils: single, params: {fraction: 0.3}}
model:
  arch: reconresnet
  arch_args: {res_blocks: 1, starting_nfeatures: 4, in_channels: 2, out_channels: 2, out_act: null}
  representation: channels
  physics: {type: cartesian, img_size: [32, 32]}
  pattern: {type: varden1d, fraction: 0.3}
  noise: {type: gaussian, snr_db: 25}
  phase: {}
  self_supervised: {type: ssdu, fraction: 0.4, centre: 4}
  lr: 1.0e-3
data:
  train: {type: measurements, root: meas/train}
  val: {type: measurements, root: meas/val}
  batch_size: 8
trainer:
  max_epochs: 3
  accelerator: cpu
  precision: 32
  enable_progress_bar: false
```

**2. Simulate measurements and remove the truth.** `simulate` writes one HDF5 file per volume and, for 2D data, one sample per
slice ([simulate](simulate.md)). The second command is Python: it writes the same samples without the array `x`:

```bash
patternenhancer simulate --config my-ssdu.yaml --input data/train/*.nii.gz --output sim_train
patternenhancer simulate --config my-ssdu.yaml --input data/val/*.nii.gz --output sim_val
```

```python
from pathlib import Path
from patternenhancer.Engineering.datasets.io.h5 import read_sample, write_sample

for split in ("train", "val"):
    for path in sorted(Path(f"sim_{split}").glob("*.h5")):
        s = read_sample(path)
        meta, affine, spacing = s.pop("meta"), s.pop("affine"), s.pop("spacing")
        s.pop("x")                                    # the ground truth stays behind
        out = write_sample(Path("meas") / split / path.name, s, meta, affine, spacing or None)
        print(out, sorted(k for k in s if k != "params"), sorted(s["params"]))
```

```text
meas/train/subj01.h5 ['x0', 'y'] ['mask']
...
meas/val/subj06.h5 ['x0', 'y'] ['mask']
```

Each file holds the measurements `y`, the initial image `x0` and the sampling mask. The `measurements` dataset reads it. A
dataset with `x` also works (the engine then logs `val_ssim` as well), but then the truth is in the batch. In training, SSDU never
reads it.

**3. Train.**

```bash
patternenhancer train --config my-ssdu.yaml --output ssdu_scratch
```

```text
`Trainer.fit` stopped: `max_epochs=3` reached.
reconresnet/ssdu_scratch: ssdu_scratch
```

The card has `data: measurements(root=train)` and `val_loss: 2.600476`. That is the SSDU loss on the validation samples, a sum of
two relative errors. It is not comparable with the `val_loss` of a supervised run, which is an image error.

## Example 2: self-supervised fine-tuning

`finetune --method self-supervised` is full fine-tuning with `self_supervised` switched on. Use it to adapt a weight that was
trained with ground truth to measurements without it, for example from another scanner. If the new recipe has no `self_supervised`,
`{type: auto}` is added. To use another method, put it in the recipe, or give
`--model.self_supervised.type=...` (and its options) on the command line.

My `my-weight` has one input and one output channel, and SSDU needs a complex output. The `--adapt` file changes the channels and
starts the first and last layers afresh. The rest of the weights are copied ([fine-tuning](finetune.md#adapt-a-parent-that-is-not-exactly-the-same-network)):

```yaml
# adapt.yaml
adapt:
  arch_args: {in_channels: 2, out_channels: 2, out_act: null}
  reinit: [intialConv.1, finalconv.1]
```

```bash
patternenhancer finetune --weight my-weight --config my-ssdu.yaml --method self-supervised \
    --adapt adapt.yaml --output ft_ssl --id reconresnet/demo-ssl
patternenhancer lineage ft_ssl
```

```text
self-supervised: trains 8352 parameters, the network has 8352
`Trainer.fit` stopped: `max_epochs=3` reached.
reconresnet/demo-ssl: ft_ssl
reconresnet/demo-ssl  [self-supervised]  measurements(root=train)
reconresnet/my-weight  [scratch]  slices(root=train)
```

A self-supervised result has no adapter (`--keep-adapter` stops with `full fine-tuning has no adapter to keep`).

## Example 3: Noise2Inverse for CT

The CT recipe `reconresnet-ct-parallel-lowdose` (shrunk in `docs/examples/`) simulates noisy sinograms from phantoms. Switch
to Noise2Inverse on the command line:

```bash
patternenhancer train --config docs/examples/reconresnet-ct-parallel-lowdose.yaml --output n2i \
    --model.self_supervised='{type: noise2inverse, splits: 2}'
```

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
reconresnet/n2i: n2i
```

The same option works for fan-beam and the other CT operators. With the shrunk recipe `pd-unet-ct-fan-sparse-view` the loss fell from 0.00011 to
0.000022 in 60 epochs.

!!! warning "It removes noise, not missing views"
    Noise2Inverse learns from the differences between two noisy reconstructions. The streaks of a sparse-view scan are not noise, and nothing in
    the data tells the network to remove them. In that fan-beam example (9 views, phantoms) the images did not get closer to the truth, although
    the loss fell; supervised training of the same model did improve them. Use Noise2Inverse for scans with many noisy views.

For multi-coil MRI (`reconresnet-2d-cartesian-multicoil`) and a 3D stack-of-stars recipe, `{type: auto}` chose SSDU and trained
(`val_loss` 2.898481 and 0.000105). Both runs used the same overrides as example 1: `--model.representation=channels`,
`--model.arch_args.in_channels=2`, `--model.arch_args.out_channels=2`, `--model.arch_args.out_act=null` and `--model.phase='{}'`.

In all three the network never sees the held-out points: changing them changes the loss but not the input of the network.

## Combine with other options

- **Supervised validation.** If the validation data have `x`, the engine logs `val_ssim` next to `val_loss`. `val_loss` stays the
  self-supervised loss.
- **Data consistency.** `model.dc` is applied at test time, as for any weight ([train](train.md#data-consistency)).
- **Patient data.** The data that make this useful are scanner data. Read [patient data](../patient-data.md) before you use any.
- **Chains.** A chain stage can use `method: self-supervised`; see [chains](finetune.md#chains).
- **Normalisation.** Without a truth, `norm: legacy` divides by the peak of each slice of `x0`, and weak slices come out too
  bright. `norm: input` multiplies the output back by that peak. See [limitations](../limitations.md#normalisation-legacy).

## Errors

| Message | What to do |
| --- | --- |
| `ssdu compares k-space, which needs the phase of the image: use representation 'channels' ...` | Use a complex output: `representation: channels` with 2 output channels, or `complex` |
| `no self-supervised method fits this operator: it has neither view angles nor a mask` | The operator is not one of the table above; use supervised training |
| `fraction=... is not between 0 and 1`, `splits=... is less than 2` | Correct the option |
| `N views cannot be split into M subsets` | Use fewer `splits`, or more views |
| `full fine-tuning has no adapter to keep` | Do not give `--keep-adapter` with `self-supervised` |
| a shape error from the network on the first batch | The recipe's `in_channels` and `out_channels` do not match `representation: channels`: they must be 2 |

## Limits

- Only operators with a `mask` or with `angles`. Radial and spiral MRI (`nufft`), super-resolution and the dynamic recipes are not
  covered.
- SSDU needs a network with a complex output, and a good SSDU result needs phase information in the data. Magnitude data with a
  synthetic phase (`phase: {}`) are for tests.
- Noise2Inverse trains the network to predict a reconstruction from a different subset of views. The network sees fewer views
  than a supervised network would, and `splits` trades the two.
- No recipe has been trained to the end with these losses.
- For test-time uncertainty see [uncertainty](uncertainty.md).
- Hold-out reduces the information the network sees in every step. The fraction and the central block are not tuned for any
  data set: `0.4` and `4` are the defaults of the code.
