# Quick start, command by command

Research use only. Every output on this page is real, with small data: random-ellipse phantoms, or the shrunk recipes in `docs/examples/`. Progress bars and library warnings are left
out. Numbers from phantoms show that a command works; they say nothing about quality on real data.

To see the options of any command: `patternenhancer <command> --help`. Options that the tables below leave out are in that help.

## Data for the examples

```bash
python - <<'EOF'
import nibabel as nib, numpy as np, torch
from patternenhancer.Engineering.datasets.phantom import Phantom
data = Phantom((32, 32), length=4)
volume = torch.stack([data[i]["x"][0] for i in range(4)]).numpy()
nib.save(nib.Nifti1Image(volume.transpose(1, 2, 0).astype("float32"), np.eye(4)), "small.nii.gz")
EOF
```

A volume is stored depth last in NIfTI; the readers return it depth first. Inputs may be NIfTI, DICOM series folders, NPY, MAT,
HDF5, fastMRI HDF5 or ISMRMRD (with the `raw` extra).

## list

Which weights, recipes and architectures fit a setting. The axes are the ones of the [weight card](cards.md#setting).

```bash
patternenhancer list --modality mri --task recon --sampling cartesian --pattern varden1d
```

```text
Ready weights (run `infer`):
  reconresnet/mri-recon-2d-varden1d05-ixit1guys-s60to90
  ...
  reconresnet/mri-recon-2d-varden1d30-ixit1hhguys-bet
Fine-tunable weights, nearest setting first (run `finetune`):
  reconresnet/mri-recon-2d-uniform10-ds6mra  (distance 1)
  ...
Recipes (run `train`):
  ksp-reconresnet-paper  [reproduces-paper]
  reconresnet-paper-varden1d  [reproduces-paper]
  fourier-pdnet-2d-cartesian-complex  [tested]
  reconresnet-2d-varden1d30  [tested]
Possible, untested architectures:
  densenet3d
  unet3d
  ...
```

(The lists are shortened here with `...`.) "Ready" weights match every axis you gave. "Possible" architectures declare that they
support the setting, but have no recipe. Add `--param spokes=30` to match a parameter.

## lineage

The chain of parents of a weight. A weight made by `finetune` names its parent on its card.

```bash
patternenhancer lineage ft
```

```text
reconresnet/demo-lora  [lora]  phantom(size=[32, 32], length=4)
reconresnet/w_reconresnet-2d-varden1d30  [scratch]  phantom(size=[32, 32], length=4)
```

## train

Train from scratch with a recipe. `--output` is the folder of the new weight; the same command continues an interrupted run, and
refuses to overwrite a finished weight. An interrupted run is only continued for the same recipe, setting, data, parent and method.
Other options go to LightningCLI.

```bash
patternenhancer train --config docs/examples/reconresnet-2d-varden1d30.yaml --output w_reconresnet-2d-varden1d30
```

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
reconresnet/w_reconresnet-2d-varden1d30: w_reconresnet-2d-varden1d30
```

The folder now holds `model.safetensors`, `config.json`, a card (`README.md`) and `run/`. See [cards](cards.md). One tutorial per
setting: [tutorials](tutorials/index.md).

## simulate

Makes training pairs on disk from fully sampled or high-resolution volumes, with the operator, pattern and noise of a recipe, and
checks them.

```bash
patternenhancer simulate --config docs/examples/reconresnet-2d-varden1d30.yaml --input small.nii.gz --output sim
```

```text
sim/small.h5
```

`sim/manifest.json` records the versions of the packages, the recipe, the setting, the seeds, and the checks (adjoint error,
requested and actual sampling fraction). `--count N` makes N simulations per volume, `--seed` fixes the seed. The same seed gives
other noise on another kind of device (CPU or GPU).

## infer

Run a weight on new data. It checks that the setting matches the weight and refuses otherwise (`--force` overrides). It never
overwrites an output: with several inputs, an output that exists or two inputs that would give the same file stop the command before
anything is computed.

```bash
patternenhancer infer --weight w_reconresnet-2d-varden1d30 --input sim/small.h5 --output rec2.nii.gz
```

```text
rec2.nii.gz
```

A file from `simulate` holds the ground truth too. `infer` never shows it to the network: that gets the measurements, or the initial
image made from them. Raw data and our own samples give NIfTI; images give the format of the input. k-space without a stored mask is
taken to be sampled where it is not zero. For fastMRI files the output has the matrix of the scanner's image, without oversampling.

Next to the image it writes `rec2.nii.gz.json`: the version, the weight id and SHA-256, the trained and the requested setting,
whether a mismatch was forced, and `"use": "research use only"`.

Useful options: `--patch D H W` and `--overlap` for 3D volumes in blended patches; `--dc hard|soft` for data consistency (raw data
only); `--uncertainty mc-dropout|weight-noise|tta --samples N` also writes a voxel-wise standard deviation (`..._std.nii.gz`);
`--size D H W` interpolates the input first (3D super-resolution). Test-time augmentation (`tta`) is refused for networks that
use the measurements, because flips of a measured image do not commute with the sampling.

## evaluate

SSIM, PSNR, RMSE and NRMSE per subject, summaries by subgroup, and paired Wilcoxon tests across subjects between two sets of
predictions (`--compare`).

```bash
patternenhancer evaluate --pred rec2.nii.gz --gt small.nii.gz --output ev3
```

```text
 by group metric  n_subjects      mean  sd    median       q25       q75
all   all   ssim           1  0.626242 NaN  0.626242  0.626242  0.626242
all   all   psnr           1 15.026673 NaN 15.026673 15.026673 15.026673
all   all   rmse           1  0.161068 NaN  0.161068  0.161068  0.161068
all   all  nrmse           1  0.177283 NaN  0.177283  0.177283  0.177283
```

With one subject there is no standard deviation (`NaN`). The folder `ev3` has `per_subject.csv`, `summary.csv`, `metrics.json`
and box plots. Pairs are matched by file name (two single files need no common
name), and the `_std` files of `infer --uncertainty` are skipped. All subjects get the same SSIM: 3D, or the mean over slices if one
volume has fewer than 11 of them (`ssim_mode` in `metrics.json`). The default data range for SSIM, PSNR and NRMSE is the maximum of each subject's
ground truth; give `--data-range` (for CT, the HU span) to fix it. Use `--meta file.csv --by scanner,contrast` for subgroups.
Statistics should be over subjects, not slices.

## profile

Parameters, multiply-accumulate operations (MACs), peak memory and time of an architecture or a weight.

```bash
patternenhancer profile --weight w_reconresnet-2d-varden1d30 --shape 1 1 32 32
```

```text
{
  "parameters": 7959,
  "macs": 991232.0,
  "peak_memory_mb": null,
  "seconds": 0.001202331855893135,
  "input_shape": [1, 1, 32, 32],
  "device": "cpu"
}
```

(The JSON is printed with one number per line; it is shown shorter here.) `peak_memory_mb` is `null` on a CPU. With
`--arch reconresnet --shape 1 1 256 256` it reports 17,266,452 parameters and 72.9 billion MACs.

## finetune

Adapt a weight to another setting or data. Methods: `full`, `partial`, `norm`, `lora`, `dora`, `ia3`, `loha`, `lokr`, `oft`,
`self-supervised`. The last one is full fine-tuning on measurements without ground truth: SSDU for operators with a mask (the network
must give complex images), Noise2Inverse for CT. `--model.self_supervised.type=...` chooses another one.
`--config` is the recipe (or file) of the new setting. The new card names the parent.

```bash
patternenhancer finetune --weight w_reconresnet-2d-varden1d30 --config docs/examples/reconresnet-2d-varden1d30.yaml \
    --method lora --rank 2 --method-args layers=[resblocks] --output ft --id reconresnet/demo-lora
```

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
lora: trains 640 parameters, the network has 7959
reconresnet/demo-lora: ft
```

The card of `ft` has `parent: reconresnet/w_reconresnet-2d-varden1d30@d927e412c617` and `method: lora`. `--keep-adapter` also
writes the adapter alone. Complex convolutions get their own low-rank update (`Engineering/peft/complex_lora.py`), because
Hugging Face PEFT does not cover them. `--adapt file.yaml` changes the architecture arguments, re-initialises layers or inflates
2D weights to 3D.

## chain

Several training stages, each from the weight of the one before. Finished stages in the output folder are skipped, so the same
command resumes a chain.

```yaml
# chain.yaml
chain:
  - init: w_reconresnet-2d-varden1d30
  - stage: finetune
    config: docs/examples/reconresnet-2d-varden1d30.yaml
    method: {type: lora, rank: 2, layers: [resblocks]}
```

```bash
patternenhancer chain --config chain.yaml --output chain1
```

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
lora: trains 640 parameters, the network has 7959
reconresnet/chain1-01-finetune: chain1/01-finetune
```

## weights

```bash
patternenhancer weights verify
```

```text
reconresnet/mri-recon-2d-varden2d10-ds6mra  ok
reconresnet/mri-recon-2d-varden2d10-ixit1hhguys-bet  ok
unet3d/mri-sr-3d-centre6p25-chaos  ok
```

The other subcommands are `add`, `lock`, `fetch` and `push`; see [weights](weights.md).

## launch

Builds a job script for SLURM, PBS or LSF, or runs it with bash. `--dry-run` prints the script and submits nothing.

```bash
patternenhancer launch --backend slurm --dry-run --gpus 1 --time 02:00:00 --name demo -- infer \
    --weight reconresnet/mri-recon-2d-varden1d30-ixit1hh --input in.nii.gz --output out
```

```text
#!/bin/bash
#SBATCH --job-name=demo
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16384M
#SBATCH --time=2:00:00
#SBATCH --output=<current folder>/patternenhancer-jobs/demo-%j.out
#SBATCH --gres=gpu:1
set -euo pipefail
patternenhancer infer --weight reconresnet/mri-recon-2d-varden1d30-ixit1hh --input in.nii.gz --output out
```

The script and the scheduler logs go to `patternenhancer-jobs/`. Add `--container image.sif --bind /data` to run inside Apptainer, and
`--array N` for an array job (`{task}` in the command is the index). Without `--backend`, the first of `sbatch`, `qsub`, `bsub`
on the path is used, and bash if there is none. A training that is interrupted by the scheduler continues when the same command
is submitted again.

## gui

A browser interface on `localhost`. It builds `patternenhancer` command lines and runs them; it does not reconstruct anything itself.
Needs the `gui` extra.

```bash
patternenhancer gui --port 7861 --root /data/study
```

The page answers after some seconds. Use `--root` (repeatable) to say which
folders it may read and write. It listens on this machine only; from elsewhere use an SSH tunnel (`ssh -L 7861:localhost:7861
host`). It records every run next to its output. The tabs and what they do are in `Viewscreen/`.

## explain

An attribution map of an image network's output in a region, with Captum (`xai` extra). Networks that need the measurements
(`pd-net`, `fourier-pdnet`, ...) are refused. The example explains 8 x 8 voxels of one slice of a published weight:

```bash
patternenhancer explain --weight reconresnet/mri-recon-2d-varden1d30-ixit1hh --input case.nii.gz --slice 4 --method saliency \
    --target 100 108 100 108 --output attr.nii.gz --png attr.png
```

It wrote `attr.nii.gz` (the map in the explained slice, zero elsewhere) and `attr.png`. Methods: `integrated-gradients`
(default, `--steps`), `saliency` and `occlusion` (`--window`). `--reference image.nii.gz` explains the error against a
reference instead of the output. An attribution map shows where the network looked, not where it was right.

## cohort

For DICOM cohorts. `audit` reads the headers and writes one row per series with pseudonyms instead of names;
`split` makes patient-level splits with one scanner held out.

```bash
patternenhancer cohort audit --root pacs --output cohort_out --links
```

```text
2 series of 1 patients, 0 with a problem: cohort_out/audit.csv
```

`audit.csv` has the columns `patient, series, modality, manufacturer, scanner, device, kernel, body_part, contrast, kvp,
image_type, thickness_mm, slices, rows, columns, increment_mm, pixel_mm, problem`. The file `folders-CONFIDENTIAL.csv` maps
pseudonyms back to folders: keep it apart. Set `PATTERNENHANCER_PSEUDONYM_KEY` so that pseudonyms cannot be recomputed from a list of
patient IDs. `--links` makes `series/<pseudonym>/` folders with links to the usable series.

```bash
patternenhancer cohort split --csv series.csv --by anatomy,stent --holdout-scanner C --fractions 0.7 0.15 0.15 --output split_out
```

It writes `splits.csv` (columns `train,val,test,heldout`), `assignment.csv` and `summary.json`. For the 60 synthetic patients of
this run: 30 train, 6 validation, 6 test, 18 held out (all patients of scanner `C`) and 1 unused. Patients are never split across
sets.

## pcct

Super-resolution of photon-counting CT, for a clinical study. Subcommands: `calibrate`, `zero-shot` (stage A), `adapt`
(stage B), `scratch` (stage C) and `test`. The tutorial is [photon-counting CT](tutorials/pcct.md); patient data: [patient-data.md](patient-data.md).

`calibrate` fits the degradation (slice profile, blur, noise) from a thin series and a thick series of the same scan. Run on two
synthetic DICOM series made by degrading a phantom with a slice width of 2.2 mm and a blur of 1.0 mm:

```bash
patternenhancer pcct calibrate --high pacs/patient-a/thin --low pacs/patient-a/thick \
    --noise-roi 2 8 0 4 0 4 --output block.yaml
```

```text
{
  "rms_hu": {"box": 5.133376556194799, "trapezoid": 6.150383159121849, "gaussian": 8.331794456152785},
  "at_bound": false,
  "noise_low_hu": 5.072585119213542,
  "noise_left_of_high_hu": 0.000426640416101693
}
```

The fit recovered `slice_fwhm: 2.16` (true 2.2) and `blur: {fwhm: 0.98}` (true 1.0). `zero-shot --models pcct-interpolation`,
`scratch --models pcct-rrdb` and `test` were also run, on phantoms and synthetic series: see the
[photon-counting CT tutorial](tutorials/pcct.md#steps). `adapt` and the zero-shot models that download pretrained networks were not
run for this page.
