# Uncertainty maps

`patternenhancer infer --uncertainty METHOD` runs the network several times with small, controlled perturbations and writes two
images: the mean of the runs and the voxel-wise standard deviation of the runs. The standard deviation is a map of how much the
output of the network moves when the network or its input is disturbed. It is a measure of the stability of the prediction, not
an error bar. This page says what each method computes, what the map can and cannot tell you, what it costs, and how to use the
fourth method (`ensemble`), which is available from Python only. Research use only.

```bash
# a weight with dropout layers (see "Make a weight with dropout" below), simulated k-space as input
patternenhancer infer --weight drop-weight --input sim/small.h5 --output unc_mc.nii.gz \
    --uncertainty mc-dropout --samples 8
```

```text
unc_mc_std.nii.gz
unc_mc.nii.gz
```

`unc_mc.nii.gz` is the mean of the 8 runs (this is the output, instead of the single run of a normal `infer`).
`unc_mc_std.nii.gz` is the standard deviation. The JSON beside the result records the method:

```text
$ cat unc_mc.nii.gz.json      (end of the file)
  ...
  "data_consistency": null,
  "use": "research use only",
  "uncertainty": {
    "method": "mc-dropout",
    "samples": 8
  }
```

The other keys of that JSON are described in [infer](infer.md#the-json-beside-each-result).

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--uncertainty` | off | One of `mc-dropout`, `weight-noise`, `tta`. Without it `infer` makes one run and no map. |
| `--samples N` | `8` | The number of runs. At least 2. For `tta` it is an upper limit (see below). |

Other settings of the methods are fixed on the command line: the random seed is 0, and the size of the weight noise is 0.01 (see
`weight-noise`). Both can be changed in Python (below). The random numbers are seeded, so a repeated run with the same inputs should
give the same maps.

## What the command writes

| File | Content |
| --- | --- |
| the normal output, for example `unc_mc.nii.gz` | The **mean** of the runs, in the same format, grid and units as a normal output. Its JSON has an `uncertainty` entry. |
| `<name>_std.nii.gz` beside it | The **standard deviation** of the runs, always NIfTI, on the grid of the mean. For `rec.nii.gz` it is `rec_std.nii.gz`; for a `.npy` or `.mat` output the extension is removed first. |

- The standard deviation is the unbiased one: it divides by `samples - 1`.
- It has the **unit of the output**. MR images that `infer` scales back to the intensities of the input have a standard deviation in
  those intensities. For CT, a standard deviation in HU has no offset (it is not shifted like an image).
- It is computed for every slice or patch and blended in the same way as the mean image, so a patched 3D run has no seams in it.
- `infer` prints the path of the standard deviation first and the path of the mean second.
- `evaluate` skips files that end in `_std.nii.gz` when you point it at a folder, so the maps can stay beside the images.
- If the output of a run already exists, or its `_std.nii.gz` does, `infer` stops before it computes anything.

## The methods

| Method | What changes between runs | Needs | Typical use |
| --- | --- | --- | --- |
| `mc-dropout` | Only the dropout layers (`nn.Dropout`, `Dropout1d/2d/3d`, `AlphaDropout`) are put in training mode, so they drop units at random. Every other layer stays in evaluation mode. | A weight trained with dropout probability above 0. | Weights trained with dropout. |
| `weight-noise` | Gaussian noise is added to every floating-point weight tensor with more than one element. The noise has a standard deviation of 0.01 times the standard deviation of that tensor. Each run starts from the original weights. | Any weight. | A weight without dropout. |
| `tta` (test-time augmentation) | The input is turned or flipped, the network runs, and the output is turned back. | A network that sees only an image. | Weights that see an initial image, not measurements. |
| `ensemble` | Python only. The runs are different weights: the engine and the engines in `members`. | Several trained engines. | You have trained more than one network for the same task. |

`mc-dropout` and `weight-noise` are the two methods of Chatterjee, Das et al. (XAI.it 2023) that the code refers to.

### mc-dropout

Dropout layers stay random at test time, and the average of several runs approximates a Bayesian prediction. If the network has
no dropout layer with a probability above 0, the command stops, because every run would give the same image and the map would
wrongly say "no uncertainty". The example recipes use `res_drop_prob: 0.0`, so their weights are refused.

### weight-noise

Each run perturbs the original weights, not the weights of the previous run, and restores them at the end. The noise level is
relative: a layer whose weights are large gets larger noise. On the phantom weight `my-weight` (see below) a level of 0.01 gave a
mean standard deviation of 0.0024 and 0.05 gave 0.0118 on one slice (units of the image, Python call with `scale`). The level is a free
choice: a small level gives a small map, and the numbers have no meaning without a calibration on your data.

### tta

The eight runs are the eight symmetries of a square: rotations by 0, 90, 180 and 270 degrees, each with and without a left-right
flip. They act on the last two (in-plane) axes of the input. Three rules limit the number:

- `--samples` takes the first `samples` of the list, so `--samples 4` uses four symmetries.
- If the image is not square, only the rotations by 0 and 180 degrees are used.
- If the weight was trained with an operator (it has `physics` in its `config.json`, which means undersampling or blurring
  artefacts that point in a direction), only the rotations by 0 and 180 degrees are used, with and without a flip: 4 runs.

So `--uncertainty tta --samples 8` on such a weight makes 4 runs. The JSON beside the result
has the number of runs that were really made (`"samples": 4`).

`tta` refuses raw data. A flipped k-space is not the k-space of a flipped image, so the measurements would not turn with the
image. With `sim/small.h5` as input:

```text
$ patternenhancer infer --weight my-weight --input sim/small.h5 --output unc_x.nii.gz --uncertainty tta
...
ValueError: tta turns images: it cannot be used with measurements, which would not turn with them
```

Give `tta` an image as input (NIfTI, DICOM, NPY or MAT): the file is then the initial image of the network.

```bash
patternenhancer infer --weight my-weight --input small.nii.gz --output unc_tta.nii.gz --uncertainty tta --samples 8
```

```text
unc_tta_std.nii.gz
unc_tta.nii.gz
```

### ensemble (Python only)

`uncertainty(engine, batch, "ensemble", members=[other_engine, ...])` returns the mean and the standard deviation over the
engine and its members. `samples` is not used: the number of runs is the number of engines. Without `members` it raises
`ensemble needs other engines in members`. The command line has no option for it. With the two phantom weights of this page
(`my-weight` trained for 6 epochs, `weak-weight` for 1) the call gave a mean standard deviation of 0.092 on one slice; two networks that were trained
for different lengths disagree much more than a perturbed copy of one network does.

## What the map means, and what it does not

The map answers one question: **where does the output change when the network or its input is perturbed in this way?** Bright
voxels are voxels in which the prediction is unstable under that perturbation.

It does not tell you:

- **How large the error is.** The unit is the unit of the image, but the number is not the expected error. A network can be
  stable and wrong. On a phantom run (two epochs of training, `drop-weight`, 8 samples) the correlation between the standard
  deviation and the absolute error against the phantom was 0.003 over all voxels; for `weight-noise` on `my-weight` it was -0.11. These
  are small networks on phantoms, and the numbers only show that the map and the error are different things.
- **Systematic errors.** If every run makes the same mistake (a wrong structure, a smoothed lesion, a hallucinated detail that
  the training data made likely), the runs agree and the standard deviation is low there.
- **Errors from the data.** Noise, motion or a mismatch between the sampling pattern of the weight and your data are in the
  input; the perturbed runs see the same input.
- **A confidence interval.** The runs are not independent draws from a posterior. Do not report the map as a probability.
- **Anything about a weight that is applied to data far from its training data.** Check the setting first
  ([infer](infer.md#choose-a-weight)).

How to use it: look at where the map is large (edges, thin structures, the regions that the sampling pattern leaves empty),
compare maps of different methods, and check on a few cases with a ground truth whether high values go with large errors
for your weight and data. Use the map to decide where to look, not to decide that an image is correct.

## Cost

A run with `--samples N` costs about N times the network part of a normal `infer`. The map is kept in memory next to the
output (one more volume of the output size) until the end. `weight-noise` also keeps a copy of the weights. Reading the data,
simulating nothing and writing the files cost the same as before. On the phantom runs of this page (a 7959-parameter network,
12 slices of 32 x 32) the time is dominated by start-up, so no useful time per sample can be given here. Measure on your GPU
with a small `--samples 2` first.

## Combine with other options

| Combination | Result |
| --- | --- |
| `--dc hard` or `--dc soft` | Data consistency is part of each run, so each of the runs is data consistent before the mean and the standard deviation are taken. |
| `--patch`, `--overlap` | The mean and the standard deviation are blended in the same way, with the same Hann weights. |
| DICOM input | The mean is written as a DICOM series; the standard deviation is a NIfTI file beside the output folder. |
| [`evaluate`](evaluate.md) | Compare the mean image with the ground truth. Use `--pred` with the folder: the `_std.nii.gz` files are skipped. |
| `--uncertainty` with several `--input` files | Each file gets its own pair of outputs. |

## Make a weight with dropout

The example recipes use `res_drop_prob: 0.0`. To try `mc-dropout`, train a copy of a recipe with a probability above 0
(2 epochs on phantoms; the recipe is in `docs/examples/`):

```bash
sed 's/res_drop_prob: 0.0/res_drop_prob: 0.2/' docs/examples/reconresnet-2d-varden1d30.yaml > drop.yaml
patternenhancer train --config drop.yaml --output drop-weight --trainer.max_epochs=2
```

```text
`Trainer.fit` stopped: `max_epochs=2` reached.
reconresnet/drop-weight: drop-weight
```

Results of the `infer` run above, on phantoms (these numbers show that the command works, not how good the maps are):

| Method | Weight | Mean of the standard deviation | Largest standard deviation |
| --- | --- | --- | --- |
| `mc-dropout`, 8 samples | `drop-weight`, p = 0.2 | 0.0146 | 0.0575 |
| `weight-noise`, 8 samples | `my-weight` | 0.0012 | 0.0044 |
| `tta`, 8 requested (4 run), image input | `my-weight` | 0.0658 | 0.2075 |

The `tta` map is larger because the input here is a clean image that the network was never trained on, so its turned versions give
different outputs. The `tta` row is not comparable with the others: it has another input.

## Python

The function and the wrapper are in `patternenhancer.Bridge.AuxiliaryEngines.Uncertainty`.

```python
from patternenhancer.Bridge.Registry import load_engine
from patternenhancer.Bridge.AuxiliaryEngines.Uncertainty import Uncertain, uncertainty
from patternenhancer.Bridge.AuxiliaryEngines.Inference import reconstruct_slices
from patternenhancer.Engineering.datasets import io

engine, card = load_engine("drop-weight")
data = io.read("small.nii.gz").data                 # (12, 32, 32): slices first

runner = Uncertain(engine, "mc-dropout", samples=8)
mean = reconstruct_slices(runner, data)             # runs the 8 passes for each batch of slices
std = reconstruct_slices(runner.replay(), data)     # returns the stored standard deviations, computes nothing
print(mean.shape, std.shape, float(std.mean()), float(std.max()))
```

```text
torch.Size([12, 32, 32]) torch.Size([12, 32, 32]) 0.027186913415789604 0.09592711925506592
```

(The input here is the clean phantom as an image, so the numbers differ from the table above, which used simulated k-space.)

`Uncertain` wraps an engine for the functions of `Inference.py` (`reconstruct_slices`, `reconstruct_patches`, ...). It returns the
mean, and keeps the standard deviations in call order. After `replay()`, the same inference call returns them, with the same
blending. Call the same function with the same data again, in the same order.

For one batch, call `uncertainty` directly:

```python
batch = {"x0": x0, "y": None, "meta": {"x0_max": x0.abs().max()[None]}}   # x0: (1, 1, H, W)
mean, std = uncertainty(engine, batch, "weight-noise", samples=8, seed=1, scale=0.05)
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `method` | required | `mc-dropout`, `weight-noise`, `tta` or `ensemble`. Another name raises `method 'x' is not one of (...)`. |
| `samples` | `8` | The number of runs. At least 2, except for `ensemble`. |
| `seed` | `0` | Seeds the random numbers of the method. The global random generator is left as it was. Two seeds gave maps that differed by up to 0.0034 (`weight-noise` on `my-weight`). |
| `scale` | `0.01` | `weight-noise` only: noise level relative to the standard deviation of each weight tensor. |
| `members` | `()` | `ensemble` only: the other engines. |

## Errors you may meet

| Message | Cause and action |
| --- | --- |
| `an uncertainty needs at least two samples` | `--samples 1`. Use 2 or more. |
| `mc-dropout: this network has no dropout layer ... with a probability above 0` | Use `weight-noise` or `tta`, or train with dropout. |
| `tta turns images: it cannot be used with measurements ...` | The input holds raw data, or the network needs the operator. Give an image as input, or use another method. |

## Limits

- `mc-dropout`, `weight-noise` and `tta` give a relative measure of stability. They are not calibrated, and the three do not agree
  with each other in size.
- `tta` is for networks that see only an image. A network that needs measurements (`pd-net`, `fourier-pdnet`, ...) cannot use it.
- `ensemble` is not on the command line. Load the engines with `load_engine` and call `uncertainty`.
- The command uses a fixed seed and the sample numbers above. If you need more control, use the Python call.
