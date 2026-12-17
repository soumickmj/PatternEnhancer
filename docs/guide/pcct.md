# Photon-counting CT super-resolution: `patternenhancer pcct`

`patternenhancer pcct` runs the stages of a planned study that tries to make a thick-slice or conventional CT series look like a thin,
sharp photon-counting CT (PCCT) series, in image space and in Hounsfield units (HU). It has five actions. `calibrate` measures the
degradation between a thin and a thick scan. `zero-shot`, `adapt` and `scratch` produce weights with and without training. `test`
compares weights on simulated scans of patients held back from training. The command is a thin layer over the ordinary training and
inference machinery: every result is a normal weight folder that [`infer`](infer.md) can use. Research use only. Not a medical device.

!!! warning
    **The examples on this page use phantoms and synthetic DICOM only.** No result on real photon-counting CT exists yet. The numbers
    shown are from tiny synthetic runs with barely trained networks, to prove that the chain runs. They say nothing about image quality, and
    nothing here is a basis for clinical use. The recipes' data and degradation are placeholders until a site has its own series and a
    calibration. See the [tutorial](../tutorials/pcct.md) and the [patient data note](../patient-data.md).

## The five actions

| Action | Stage | What it does | Writes |
| --- | --- | --- | --- |
| `calibrate` | before all | Fits the slice profile, the in-plane blur and the noise that turn a thin series into a thick one. | a YAML block (`--degradation`) |
| `zero-shot` | A | Makes weight folders without training: interpolation, DRUNet plug-and-play, RAM. | one folder per model (four for interpolation) |
| `adapt` | B | Starts from existing weights and fine-tunes: one run per model and per method. | `<model>-<method>` folders |
| `scratch` | C | Trains the same architectures from random weights. | one folder per model |
| `test` | all | Simulates thick scans from thin ones of the held-back patients, super-resolves them and compares the weights. | tables and a settings file |

Stage D (pre-training on public CT, then fine-tuning on the site's data) is a chain: `patternenhancer chain --config executors/SuperRes/pcct-chain.yaml`.
It has not been run yet.

The order of work:

```text
DICOM tree --cohort audit--> series/ links --cohort split--> splits.csv, assignment.csv
thin + thick series of one scan --calibrate--> degradation.yaml
splits + degradation --zero-shot / adapt / scratch--> weights --test--> report
```

## A first run on synthetic data

The commands below ran end to end on 14 synthetic series of 13 patients (phantoms of 24 x 24 x 24 voxels at 0.4 mm, written as CT series with made-up patient IDs, as in
`tests/test_pcct.py`). Each series is one thin scan; the thick scans are **simulated** by `test`. The same data are used on the
[cohort page](cohort.md): follow it to get `audit/series/*` and `cohort.csv`, then see [The synthetic data](#the-synthetic-data) below for the split and the calibration pair.

**1. Calibrate.** One more phantom was degraded to a thick series (slice width 2.2 mm, step 1.6 mm, blur 1.0 mm, noise 5 HU), so that the
fit has a known answer:

```bash
patternenhancer pcct calibrate --high cal/thin --low cal/thick --noise-roi 2 8 0 4 0 4 --output block.yaml
```

```text
{
  "rms_hu": {"box": 5.12, "trapezoid": 6.12, "gaussian": 8.26},
  "at_bound": false,
  "noise_low_hu": 5.07,
  "noise_left_of_high_hu": 0.0004
}
```

(The real output has one number per line, with more digits.) The fit found `slice_fwhm: 2.16` (true 2.2) and `blur: {fwhm: 0.98}` (true 1.0).

**2. Zero-shot interpolation, from scratch with a tiny budget, and a test.** The recipes cut 64-voxel patches. These volumes have 24, so
the block gets `img_size: [16, 16, 16]` (explained under [Limits](#limits)):

```bash
python - <<'EOF'
t = open("block.yaml").read().replace("physics:\n", "physics:\n  img_size: [16, 16, 16]\n", 1)
open("block16.yaml", "w").write(t)
EOF
patternenhancer pcct zero-shot --models pcct-interpolation --data 'audit/series/*' --cohort split_nohold \
    --degradation block16.yaml --output zs
patternenhancer pcct scratch --models pcct-rrdb --data 'audit/series/*' --cohort split_nohold \
    --degradation block16.yaml --output sc --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=1
patternenhancer pcct test --weights zs/pcct-interpolation-linear zs/pcct-interpolation-cubic sc/pcct-rrdb \
    --data 'audit/series/*' --cohort split_nohold --split test --output rep
```

```text
interpolation/pcct-interpolation-linear: zs/pcct-interpolation-linear
interpolation/pcct-interpolation-cubic: zs/pcct-interpolation-cubic
interpolation/pcct-interpolation-lanczos: zs/pcct-interpolation-lanczos
interpolation/pcct-interpolation-sinc: zs/pcct-interpolation-sinc
...
rrdb/pcct-rrdb: sc/pcct-rrdb
...
metric                                         bias     nrmse       psnr        rmse      ssim
weight
interpolation/pcct-interpolation-cubic     1.060702  0.037290  28.568363  152.700820  0.640012
interpolation/pcct-interpolation-linear    1.169683  0.038895  28.202215  159.275145  0.607137
rrdb/pcct-rrdb                           104.607735  0.103536  19.698333  423.978592  0.082346
```

The table is the median over the 8 patients of the test split, per metric. These are scores on **synthetic phantoms** with a network that saw two training
batches. As expected, the barely trained RRDB is worse than interpolation. The `scratch` and `zero-shot` runs took minutes on a busy shared machine,
mostly start-up time of the file system. When a process ends, you may see `OSError: [Errno 16] Device or resource busy` about a temporary folder
(`pymp-...`): it comes from the clean-up of multiprocessing on some network file systems. The weight was written before it.

## The synthetic data

The series `audit/series/*` and the split come from the [cohort page](cohort.md#the-synthetic-data). The split used here keeps no scanner out
and gives most patients to the test set, so that the paired tests have the 6 patients they need:

```bash
patternenhancer cohort split --csv cohort.csv --by scanner,contrast,anatomy --fractions 0.2 0.2 0.6 --seed 0 --output split_nohold
```

The calibration pair `cal/thin` and `cal/thick` (one phantom of 40 x 40 x 40 voxels, degraded with the operator of the code base to a slice width of 2.2 mm,
a step of 1.6 mm, a blur of 1.0 mm and noise of 5 HU) was made by the script below, saved as `calgen.py`. It needs `gen_lib.py`: the part of
`gen.py` of the cohort page above the line `root = Path(sys.argv[1])`. Run `python calgen.py cal .` in the folder that holds both files.

```python
import sys, torch, pydicom, numpy as np
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from gen_lib import write_series, NORMAL
from patternenhancer.Engineering.datasets.phantom import Phantom
from patternenhancer.Engineering.physics.calibration import ct_image_noise
from patternenhancer.Engineering.simulate import Simulator
root = Path(sys.argv[1])
truth = Phantom((40, 40, 40), length=1, n_ellipses=30, window=(-1000, 800))[0]["x"][None]
physics = {"type": "sr-ct", "img_size": (40, 40, 40), "spacing": 0.4, "slice_fwhm": 2.2, "slice_increment": 1.6, "slice_profile": "box", "blur": {"fwhm": 1.0}}
low = Simulator(physics, fine=2).measure(truth)
low = ct_image_noise(low, None, torch.Generator().manual_seed(0), 5.0, 0.4, {"peak": 0.5})
write_series(root / "thin", truth[0, 0].numpy(), 0.4, patient="P50")
uid = write_series(root / "thick", low[0, 0].numpy(), 1.6, patient="P50")
for f in (root / "thick").iterdir():
    ds = pydicom.dcmread(f); ds.ImagePositionPatient = [round(float(a + b), 6) for a, b in zip(ds.ImagePositionPatient, NORMAL * 0.6)]; ds.save_as(f)
print(low.shape)
```

## Options shared by `zero-shot`, `adapt` and `scratch`

| Option | Default | Meaning |
| --- | --- | --- |
| `--models RECIPE ...` | see each action | The `pcct-*` recipes to run. |
| `--data GLOB` | the recipe's phantoms | Glob of the thin, sharp series, for example `'audit/series/*'`. Quote it. Needs `--cohort`. |
| `--cohort DIR` | none | The output of [`cohort split`](cohort.md). `--data` without it stops with `--data needs --cohort, the output of ...: patients must not be in two splits`. |
| `--degradation FILE` | the recipe's placeholders | The YAML block of `calibrate` (or one you write). |
| `--output DIR` | required | A folder; one weight folder per model is made in it. Folders that already hold `model.safetensors` print `<name>: finished before, skipped`, so the same command continues a stage. |
| any other option | | Goes to LightningCLI for every model alike: `--trainer.max_epochs=5`, `--model.loss=mse`, `--model.lr=1e-4`. They come last and win over everything above. |

With `--data`, the command builds the data options for you: `--data.train` from the series of the split `train` (patches of the size of the recipe's
`physics.img_size`, 16 patches per volume, in HU) and `--data.val` from `val` (8 fixed patches per volume). With `--degradation`, the block replaces the `physics`
entries of the recipe (`type` stays, so the Fourier recipes keep their operator), the noise, and the slice width and step in the setting head of the weight card.
What the block can hold: the keys of an [`sr-ct` operator](operators.md) and a `noise: {type: ct-image, ...}` entry.

All `pcct-*` recipes share the data, HU window, loss and training budget of `pcct-unet3d` and change only the model, so that a comparison is fair.

## `calibrate`

```text
patternenhancer pcct calibrate --high THIN --low THICK [--noise-roi D0 D1 H0 H1 W0 W1] --output block.yaml
```

| Option | Meaning |
| --- | --- |
| `--high` | The thin, sharp series (DICOM folder or any readable volume). |
| `--low` | A thick series **of the same scan**, or a registered scan of the same object on the target scanner. |
| `--noise-roi` | A homogeneous region, six voxel indices in the `--low` volume (depth, height, width start and stop). Without it the block has no noise entry. |
| `--output` | The YAML file. |

Both volumes need parallel axes; the first must have the smaller voxels (`the two volumes must have parallel axes, and the first one the
smaller voxels: resample one of them`). Give a region of the scan with structure: the whole fit is a least-squares problem over the slice-profile width and
the blur width, for each of three profile shapes (`box`, `trapezoid`, `gaussian`). The volumes must fit into memory several times.

The printed report:

| Key | Meaning |
| --- | --- |
| `rms_hu` | Root-mean-square misfit in HU for each profile shape. The best shape is written to the block. |
| `at_bound` | `true` if a fitted width sits at the end of its allowed range. The command then prints `WARNING: a width is at the limit of its range: the pair does not determine it, do not use this block`. |
| `noise_low_hu` | Noise (standard deviation, HU) in the region of the thick scan. |
| `noise_left_of_high_hu` | Noise that the thin scan leaves in the same region after degradation; it is subtracted. |

Check that `rms_hu` is close to `noise_low_hu`: then the fit explains the structure down to the noise. The block written (shortened):

```yaml
# patternenhancer pcct calibrate; quality of the fit: {"rms_hu": {...}, "at_bound": false, ...}
physics:
  type: sr-ct
  spacing: [0.4, 0.4, 0.4]
  slice_profile: box
  slice_fwhm: 2.16
  slice_increment: 1.6
  blur: {fwhm: 0.98}
  factor: [1.0, 1.0]
noise:
  sigma: 5.07
  pixel_mm: [0.4, 0.4]
  nps: [[0.0, 0.625, 1.25, 1.875], [0.0, 6.06, 2.83, 0.41]]
  type: ct-image
```

`calibrate` took about a minute on a busy machine for 40 x 40 x 40 voxels.

## `zero-shot`

Stage A. Nothing is trained: the published weights, if any, and the settings are written as a weight folder, so that `test` and `infer` treat them like trained models.
Without `--models` **all three** recipes below are run, so a bare `pcct zero-shot` downloads the DRUNet and RAM networks. Use `--models pcct-interpolation` to stay offline.

| Recipe | Result | Needs |
| --- | --- | --- |
| `pcct-interpolation` | Four folders: `pcct-interpolation-linear`, `-cubic`, `-lanczos`, `-sinc` | nothing |
| `pcct-drunet-pnp` | DRUNet plug-and-play. Fetches pretrained DRUNet weights. | network or a local cache |
| `pcct-ram` | RAM. Fetches pretrained weights. | network or a local cache |

All three are `experimental`. The two with pretrained networks have not been compared on real data. Their weights are BSD-3-Clause.
because the licence of the library covers its code, not the weights. Offline: [configuration](../configuration.md#offline-mode).

## `adapt`

Stage B. Starts from the weight of a parent and trains one run for every model and every fine-tuning method.

| Option | Default | Meaning |
| --- | --- | --- |
| `--models` | all three below | Recipes with a known parent. |
| `--method M ...` | `norm lora full` | One or more of `norm`, `lora`, `dora`, `full`. See [fine-tuning](finetune.md). |
| `--rank N` | 8 | Rank of `lora` and `dora`. |
| `--parent WEIGHT` | the table below | Start from this weight instead. Needs exactly one `--models`. |
| `--adapt FILE` | none | With `--parent`: a YAML file `{arch_args: ..., reinit: [...], inflate: mean or centre}` for a parent that does not fit exactly. |

| Recipe | Parent weight | What is changed to fit CT |
| --- | --- | --- |
| `pcct-unet3d` | `unet3d/mri-sr-3d-centre6p25-chaos` | nothing |
| `pcct-reconresnet` | `reconresnet/mri-recon-2d-varden1d30-ixit1hhguys-bet` | 2D kernels inflated to 3D (`inflate: centre`), linear output head, last layer re-learnt |
| `pcct-reconresnet-slicewise` | the same, converted to the slice-wise architecture once (`converted-parent/`) | linear head, last layer re-learnt |

None of the parents has seen CT. `adapt` keeps the **HU window and normalisation of the CT recipe**, not those of the MRI parent. A recipe without a known parent stops with
`no pretrained weight is known for <recipe>: give one with --parent`.

```bash
patternenhancer pcct adapt --models pcct-unet3d --method norm --data 'audit/series/*' --cohort split_nohold \
    --degradation block16.yaml --output ad --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=1
patternenhancer lineage ad/pcct-unet3d-norm
```

```text
unet3d/pcct-unet3d-norm: ad/pcct-unet3d-norm
unet3d/pcct-unet3d-norm  [norm]  patches(root=*, split_csv=splits.csv, units=hu, patch_size=[16, 16, 16], split=train, per_volume=16)
unet3d/mri-sr-3d-centre6p25-chaos  [scratch]  CHAOS T1 dual (in and opposed phase)
```

!!! warning
    The new card inherits the **licence of the parent**: here `CC-BY-NC-SA-4.0` (non-commercial, share-alike), because the parent was trained on
    a data set with that licence. A weight adapted from it carries the same terms. See [licensing](../licensing.md).

## `scratch`

Stage C. The same architectures with random weights, with the data of the recipe or of `--data`. The default list is all ten `tested` recipes:
`pcct-unet3d`, `pcct-unet-mss`, `pcct-rrdb`, `pcct-shuffleunet`, `pcct-reconresnet`, `pcct-reconresnet-slicewise`, `pcct-pd-net`, `pcct-pd-unet`,
`pcct-fourier-pdnet`, `pcct-fourier-pdunet`. Every architecture is described on the [models page](models.md). Use `--models` to choose, and plan the time: the
default budget of the recipes is 100 epochs or two days, whichever comes first (`trainer.max_epochs`, `trainer.max_time`).

## `test`

Compares weights on **simulated** scans of patients that were held back.

```text
patternenhancer pcct test --weights W1 W2 ... --data GLOB --cohort DIR [--split val|test|heldout]
                          [--by COLUMNS] [--degradation FILE] [--assumed-width X] [--data-range HU]
                          [--patch D H W] [--overlap F] [--device DEVICE] --output DIR
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--weights` | required | Weight folders or ids. The **first** is the reference: all others are tested against it. Two weights may not have the same id. |
| `--data`, `--cohort` | required | As above. The cohort folder needs `splits.csv` and `assignment.csv`. |
| `--split` | `test` | `val`, `test` or `heldout` (the held-out scanner of `cohort split --holdout-scanner`; refused if there is none: `no files for ... in split 'heldout'`). |
| `--by` | `scanner,contrast,anatomy,stent` | Columns of `assignment.csv` for the subgroup summaries. Every column named here must exist. |
| `--degradation` | the first weight's | Simulate the thick scans with this block, instead of the degradation stored in the first weight. All models see the same simulated scans. |
| `--assumed-width` | `1.0` | Robustness test. The models are told that the slice profile is this many times as wide as the one used to simulate the scans. Models that do not use the operator (interpolation, plain image networks) are unchanged by it. |
| `--data-range` | `4095` | HU span for SSIM, PSNR and NRMSE. Fix it in your protocol. |
| `--patch D H W`, `--overlap` | the training patch, `0.5` | Patch size (high-resolution voxels) and overlap of the patch-wise inference. Overlapping patches are blended with a Hann weight. |
| `--device` | GPU if there is one | `cpu`, `cuda`. |
| `--output` | required | Folder for the results. |

For each series of the chosen split, the thin volume is cropped so that the thick slices fill it exactly, the thick scan is simulated (with a seed from the file name,
so it is the same for every weight and every run), each weight super-resolves it, and the result is compared with the thin volume. The simulation works on the whole volume at once, on the CPU, with a finer
grid: about 10 GB of memory for 512 x 512 x 300 voxels, according to the code. The high-resolution slice distance must match the recipe's `spacing` to within 5 %.

### Output files

| File | Content |
| --- | --- |
| `per_series.csv` | One row per weight and series: `bias` (mean of output minus truth, HU), `ssim`, `psnr`, `rmse`, `nrmse`, plus `patient` and the `--by` columns. |
| `summary.csv` | Per weight, metric and subgroup (`by`, `group`): `n_subjects`, `mean`, `sd`, `median`, `q25`, `q75`. **The patient is the unit**: series of one patient are averaged first. |
| `comparison.csv` | Paired two-sided Wilcoxon signed-rank test of every other weight against the first, across patients: `median_difference` (weight minus reference), `statistic`, `p` and `p_holm` (Holm correction over all models and metrics). Only with at least 6 patients in the split. Otherwise the command prints `no paired tests: fewer than 6 patients`. |
| `cost.csv` | `parameters` and `seconds_per_volume` (median over the volumes, on this device and machine). |
| `settings.json` | The split, the simulated physics and noise, `assumed_width`, the exact definitions of the metrics, the test, and the device. |

The metric definitions in `settings.json`: SSIM with a Gaussian window of 11 and sigma 1.5, 5-voxel border cropped; PSNR as `10 log10(data_range^2 / MSE)`;
RMSE in HU; NRMSE as `RMSE / data_range`. For the synthetic run, `comparison.csv` (cubic against linear, 8 patients) had `p = 0.0078` for every metric
(the smallest value possible with 8 pairs) and `p_holm = 0.078`. See [evaluate](evaluate.md) for the tests.

The robustness run, `--assumed-width 1.5`, with the linear interpolation and the RRDB, gave **exactly the same** numbers as the run with 1.0: neither of
them uses the slice profile. The test shows an effect only for networks that apply the operator, such as the primal-dual networks.

## Use a weight: `infer`

A weight from any action is a normal weight folder. Give `infer` a thick DICOM series; it returns a derived series on the finer grid, over the same field of view, in HU:

```bash
patternenhancer infer --weight zs/pcct-interpolation-linear --input cal/thick --output sr_lin --deidentify
```

See the output below. `--deidentify` empties direct identifiers of the header (see the [patient data note](../patient-data.md)). Without it the derived series keeps
**all** header data of the input.

```text
sr_lin/ser-bd1ee08a90fc
```

The folder `sr_lin/` now holds the series folder (its name is the pseudonym of the series) and `ser-bd1ee08a90fc.json`, a record of the
weight (id and hash), its trained setting and the version. Reading the result back:

```python
from patternenhancer.Engineering.datasets import io

before, after = io.read("cal/thick"), io.read("sr_lin/ser-bd1ee08a90fc")
print(tuple(before.data.shape), before.spacing)
print(tuple(after.data.shape), after.spacing)
```

```text
(10, 40, 40) (1.6, 0.4, 0.4)
(40, 40, 40) (0.4, 0.4, 0.4)
```

The shape is (slices, rows, columns) and the spacing is in mm. The DICOM header of the new series says `ImageType` `DERIVED`, `SECONDARY` and the
series description `AI-processed, research use only`; the patient name is a pseudonym. `PatientIdentityRemoved` stays `NO`, because
`--deidentify` does not remove UIDs.

## Limits

- **Phantoms only.** The recipes' data and degradation are placeholders. Nothing has been trained or tested on real PCCT data.
- **Patch size.** The patches have the size `physics.img_size`: 64 voxels in the recipes. Smaller volumes need a smaller size, in the block file (as in the
  example above) or with `--model.physics.img_size=[16,16,16]`.
- **Slice distance.** The thin series must be `spacing[0]` of the recipe apart (0.4 mm by default) to within 5 %: otherwise
  `the high-resolution slices are 0.4 mm apart, the recipe says 0.8 mm: calibrate on these data, or give --model.physics.spacing`. Resample the series, or calibrate on these data so that the block carries the right `spacing`. You can also
  give `--model.physics.spacing=[0.8,0.4,0.4]`. Only the first value, the slice distance, is checked against the data.
- **One degradation for all models.** The simulation of `test` uses the first weight's physics, or `--degradation`. A model that works with a wrong operator
  is exposed by `--assumed-width`, not by default.
- **Memory.** `test` simulates a whole volume on the CPU. Large series need much memory.
- **Metrics are image similarity**, not a reader task. A network can invent or remove small structures such as fine implants. The tutorial plans a reader-task measure
  agreed with the clinicians as the primary one.
- **Licences.** An adapted weight carries the licence of its parent. The zero-shot weights of DRUNet and RAM are BSD-3-Clause.
- **Patient data stay on site.** Weights trained on them stay on site until the people responsible have approved their release in writing.

See also the [cohort page](cohort.md) for the data preparation, the [tutorial](../tutorials/pcct.md), [configuration](../configuration.md),
[troubleshooting](../troubleshooting.md) and [every option](../cli-reference.md).
