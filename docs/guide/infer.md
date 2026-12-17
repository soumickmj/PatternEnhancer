# Infer

`patternenhancer infer` runs a trained weight on new data and writes the reconstructed image next to a JSON file that records which
weight made it. This page covers how to choose a weight, which input files are accepted and what the network receives from each of them, every
option, data consistency, patches, dynamic and prior-based models, super-resolution geometry, DICOM output, intensity scaling and
the JSON file. Research use only: the outputs are not for clinical decisions.

## A small weight for the examples

Every example on this page runs in minutes on a CPU, with a weight trained for 6 epochs on random-ellipse phantoms. Such a weight
is a test of the pipeline and has no quality. Make the data and the weight first:

```bash
python - <<'EOF'
import nibabel as nib, numpy as np, torch
from patternenhancer.Engineering.datasets.phantom import Phantom
data = Phantom((32, 32), length=12)
volume = torch.stack([data[i]["x"][0] for i in range(12)]).numpy()      # (12, 32, 32), slices first
nib.save(nib.Nifti1Image(volume.transpose(1, 2, 0).astype("float32"), np.eye(4)), "small.nii.gz")   # NIfTI keeps depth last
EOF
patternenhancer train --config docs/examples/reconresnet-2d-varden1d30.yaml --output my-weight
patternenhancer simulate --config docs/examples/reconresnet-2d-varden1d30.yaml --input small.nii.gz --output sim
```

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
reconresnet/my-weight: my-weight
sim/small.h5
```

`docs/examples/reconresnet-2d-varden1d30.yaml` is the recipe `reconresnet-2d-varden1d30` with small sizes. Its card names the full-size
setting, although the network is tiny. Use these weights for the examples only, and never put them on `PATTERNENHANCER_WEIGHTS_PATH`
for real work. See [train](train.md) and [simulate](simulate.md).

The minimal example:

```bash
patternenhancer infer --weight my-weight --input sim/small.h5 --output rec.nii.gz
```

```text
rec.nii.gz
```

`rec.nii.gz` is the reconstruction `(12, 32, 32)` (a NIfTI file with the slices on the third axis) and `rec.nii.gz.json` records its
origin. The simulated file holds the ground truth too; `infer` never shows it to the network (see "What the network gets").

## Choose a weight

### `list`

`patternenhancer list` answers: which weights, recipes and architectures fit my setting? The setting is a point on a few axes. Every
axis you give must match; an axis you leave out matches anything.

| Option | Values |
| --- | --- |
| `--modality` | `mri`, `ct` |
| `--task` | `recon`, `sr`, `denoise`, `moco` |
| `--dim` | `2d`, `3d`, `2d+t`, `3d+t` |
| `--sampling` | `cartesian`, `radial`, `spiral`, `stack-of-stars`, `parallel`, `fan`, `cone`, `image` |
| `--domain` | `image`, `dual`, `kspace`, `sinogram` |
| `--dtype` | `real`, `complex` |
| `--coils` | `single`, `multi` |
| `--pattern` | `varden1d`, `varden2d`, `uniform`, `equispaced`, `random`, `poisson`, `centre`, `highfreq`, `golden-angle`, `equidistant`, `spiral`, `sparse-view`, `limited-angle`, `limited-view`, `truncated`, `full`, `kspace-truncation`, `image-resample`, `slice-thickening`, `mtf-blur`, `motion`, `none` |
| `--param KEY=VALUE` | A parameter of the setting such as `fraction=0.3` or `spokes=30`. The value is read as YAML. Repeat it for several. |

(`sampling image` means that the measurement is itself an image, as for super-resolution. The meaning of the axes is in
[concepts](../concepts.md) and [weight cards](../cards.md#setting).)

```bash
patternenhancer list --modality mri --task recon --sampling cartesian --pattern varden1d --param fraction=0.3
```

```text
Ready weights (run `infer`):
  reconresnet/mri-recon-2d-varden1d30-ixit1guys-s60to90  [CC-BY-SA-4.0]
  reconresnet/mri-recon-2d-varden1d30-ixit1hh  [CC-BY-SA-4.0]
  ...
Fine-tunable weights, nearest setting first (run `finetune`):
  reconresnet/mri-recon-2d-varden1d05-ixit1guys-s60to90  (distance 0.1)
  ...
Recipes (run `train`):
  ksp-reconresnet-paper  [reproduces-paper]
  reconresnet-paper-varden1d  [reproduces-paper]
  reconresnet-2d-varden1d30  [tested]
  dualspace-resnet-paper  [experimental]
Possible, untested architectures:
  densenet3d
  unet3d
  ...
```

| Section | Meaning |
| --- | --- |
| Ready weights | The card of the weight matches every axis and parameter that you gave. The licence follows in brackets. Run `infer`. |
| Fine-tunable weights | The setting differs. The distance adds a cost for each axis that differs (large for the modality, small for the pattern; 0.1 for each differing parameter). Adapt with [finetune](finetune.md). |
| Recipes | Recipes for the setting, best status first: `reproduces-paper`, `tested`, `experimental`. |
| Possible, untested architectures | An architecture says it supports the setting, but there is no recipe. |

`list` only knows weights that are found (next section). With no option it lists everything.

### Weight ids and where weights are found

`--weight` takes one of four forms:

| Form | Example | Notes |
| --- | --- | --- |
| An id | `reconresnet/mri-recon-2d-varden1d30-ixit1hh` | `<architecture>/<name>`. Found in the sources below. |
| An id with a hash | `reconresnet/my-weight@dbfcbe1bf649` | The start of the SHA-256, at least 6 characters; cards use 12. Use it to pin one version. |
| A folder | `./my-weight` or `/data/weights/my-weight` | A folder that holds `model.safetensors`, `config.json` and `README.md`. |
| A Hugging Face address | `hf://<org>/<repo>@<revision>` | Downloaded on first use into the cache, then used from there. |

An id is looked up in this order (the full description is in [weights](../weights.md)): the folder named by `PATTERNENHANCER_WEIGHTS`
(for container images), the folders in `PATTERNENHANCER_WEIGHTS_PATH` (separated by `:`; the folders are searched at any depth for
`model.safetensors`), the download cache (`PATTERNENHANCER_CACHE`, default `~/.cache/patternenhancer`), and the lock file of the
package, which points to the Hugging Face repository of each released weight. A local copy wins over a lock file entry with the same id.
A weight in your working folder is **not** found by id: give its folder, or add its parent folder to `PATTERNENHANCER_WEIGHTS_PATH`.
(After `export PATTERNENHANCER_WEIGHTS_PATH=$PWD/store`, `list` showed `reconresnet/my-weight  [no licence stated]` among the ready
weights; before, it did not.)

!!! note
    A repository that is not found stops with a Hugging Face error. With `HF_HUB_OFFLINE=1` a weight that is not on disk stops with `<name> is not in this image and
    downloads are off (HF_HUB_OFFLINE=1)`. If the owner of a repository asks you to accept terms first, accept them on the web page and
    set `HF_TOKEN`.

### Hash pinning and verification

Every time a weight is loaded, the SHA-256 of `model.safetensors` is compared with the expected one: the one in the lock file for a
released weight, else the one on the card. A different file stops the run (here the last byte of a copy was changed):

```text
$ patternenhancer infer --weight tamper/my-weight --input sim/small.h5 --output tampered.nii.gz
ValueError: reconresnet/my-weight: model.safetensors has hash 275d5c534d84be701e2afd22bdc4a90bd891fd6137be17a11402a9374d54a243, expected dbfcbe1bf6499973b057c120f980a1bb011ff167ee083392dab3550573049603
```

For a weight in the lock file the hash of `config.json` is checked too. A weight whose card has no SHA-256 is refused.

`<id>@<start of the hash>` (6 digits or more) picks the version with that hash among the folders that have the id. If none has it:

```text
ValueError: reconresnet/my-weight is here, but not the version with hash 000000000000
```

Anything after `@` that is not at least 6 hexadecimal digits is refused. The full hash is `weight_sha256` in the JSON of an earlier run.

If two folders have the same id but different hashes, `infer` takes the first and prints a warning that lists all the hashes and
folders. `patternenhancer lineage <weight>` prints the chain of parents of a weight.

### The setting check

`infer` compares the setting of the weight with the axes that you give on its own command line (`--modality`, `--task`, ..., `--param`):

```text
$ patternenhancer infer --weight my-weight --input sim/small.h5 --output bad.nii.gz --modality ct
reconresnet/my-weight was trained for {'modality': 'mri', 'task': 'recon', 'dim': '2d', ...}, not for {'modality': 'ct'}. Use `finetune` to adapt it, or --force to run it anyway.
```

`--force` runs anyway and writes `"setting_mismatch_forced": true` in the JSON. **If you give no axis, nothing is checked.** The check is
only as good as what you say; put the axes of your data on the command line in scripts.

## Inputs, and what the network gets

`--input` takes one or more files or folders. The format is found from the file, not from the option.

| Input | What it is | What the network gets | Output |
| --- | --- | --- | --- |
| NIfTI (`.nii`, `.nii.gz`) | An image volume. The third file axis becomes the first axis `D`: the volume is `(D, H, W)`. A 4D file `(H, W, D, T)` becomes `(T, D, H, W)` and is a dynamic series. | The image itself, as the initial image `x0` (for example a zero-filled or low-resolution image). | NIfTI |
| NPY | An array `(D, H, W)`, `(T, D, H, W)`, or `(H, W)` (one slice). Unit spacing, identity affine. | As NIfTI. | `.npy` |
| MAT | MATLAB v5 or v7.3. The file must hold exactly one numeric 3D array; the third axis becomes the first. | As NIfTI. | `.mat` |
| DICOM | A folder with one CT or MR series (or one file, or an enhanced multi-frame file). | The image in HU (CT) or stored units (MR): `stored * RescaleSlope + RescaleIntercept`. | A new DICOM series |
| HDF5 from `simulate` | A sample with `x` (ground truth), `x0`, `y` (measurements), `params` (mask, ...). | The measurements `y` and the sampling parameters, through the operator of the weight. The ground truth is not shown. | NIfTI |
| fastMRI HDF5 | A file with a `kspace` dataset. | The k-space, through the operator of the weight (below). | NIfTI |
| ISMRMRD raw | `.h5`, `.hdf5` or `.mrd` with `dataset/data` and `dataset/xml`. Needs the optional `ismrmrd` package, and `torchkbnufft` for radial data. | As fastMRI. Cartesian 2D multi-slice or radial; 3D Cartesian and several repetitions are refused. | NIfTI |
| Several inputs | `--input a b c ...` | Each one on its own, in order. | One output each |

Raw formats other than the above (`.h5` from `simulate`, fastMRI, ISMRMRD) give NIfTI because they cannot be written back. The input
formats are described in [file formats](data-formats.md).

### Raw data: k-space and sinograms

If the file holds measurements (`y`), `infer` uses them when the weight can. The weight's `config.json` contains its operator
(`physics`: Cartesian FFT, radial NUFFT, ...). `infer` then:

1. builds the sampling parameters from the file: the stored `mask` (or the radial trajectory `om`), or, if there is none, a mask
   that is 1 wherever the k-space is not zero (in any coil);
2. makes the initial image from the measurements with the operator (the zero-filled inverse transform for Cartesian data);
3. runs the network, and, if you asked for it, data consistency (below).

Whether the weight can use the data:

| File | Weight | Result |
| --- | --- | --- |
| single-coil raw data | any weight with an operator | Measurements are used. |
| multi-coil raw data | a weight whose operator takes coil maps | Measurements are used. Without `coil_maps` in the file, ESPIRiT maps are estimated from the centre of k-space (Cartesian data only; non-Cartesian multi-coil data need `coil_maps` in the file). |
| multi-coil raw data | a weight without coil maps | A warning on stderr, and the network gets the coil-combined image stored in the file: `warning: reconresnet/my-weight cannot use these raw data (4 coils): it gets the coil-combined image of the file` |
| an image | a weight that needs measurements (`pd-net`, `fourier-pdnet`, ...) | Stops: `fourier-pdnet/pd-weight needs measurements (k-space or sinograms) that fit it; this file has only an image`. |

A simulated multi-coil file, reconstructed with a multi-coil weight (`docs/examples/reconresnet-2d-cartesian-multicoil.yaml`), ran,
also with `--dc hard`. A four-coil fastMRI-style file with the single-coil weight gave the warning above. These test files are
synthetic (phantoms with Gaussian coil sensitivities, written by a short script).

For fastMRI files the volume data of the file (`reconstruction_rss`, else a root-sum-of-squares image) is only the reference. The network
gets the image made from `kspace`. The output has the matrix of the scanner's image (the oversampled k-space is cropped in the centre).
fastMRI files and `simulate` files are read only: `infer` writes NIfTI instead.

A file of `simulate` that the weight cannot use as raw data (for example a weight without an operator) is treated as an image: the
network gets the initial image `x0` of the file, never the ground truth `x`. An HDF5 file with `x` only (no `x0`) is treated as an image
volume whose pixels are the `x`.

An image volume that is also given to a weight with an operator is just an input image. This works as in the file `small.nii.gz`
run through `my-weight`: the clean phantom is taken as an initial image and is not undersampled. The result is not a meaningful
reconstruction; it shows that a NIfTI file is read as an initial image.

### Which route a volume takes

| Weight | Route |
| --- | --- |
| 2D (`dim: 2d`) | Slice by slice along the first axis, in batches of 8 slices for images and 4 slices for raw data. |
| 3D | One volume, or blended patches (`--patch`). |
| 3D super-resolution with a `sr-ct` operator | Super-resolution on a finer grid (section below). |
| 4D input | Dynamic: one time point after the other (section below). |
| A raw 3D sample (operator with a 3D image size) | The whole volume at once; `--patch` is not used for measurements. |

There is no `--batch-size` option: the batch sizes are fixed in `Inference.py` (the Python functions have a `batch_size` argument).

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--weight` | required | An id, an id with hash, a folder or an `hf://` address. |
| `--input` | required | One or more files or folders. |
| `--output` | required | A folder, or, with one input, a file of the right format. See below. |
| `--device` | `cuda` if available, else `cpu` | A torch device. Use `--device cpu` on a shared GPU. |
| `--size D H W` | none | First interpolate the input (trilinear) to this grid over the same field of view. For 3D super-resolution weights that refine an interpolated image. |
| `--prior FILE` | none | A second input: the other contrast on the grid of the input, or the static scan of a dynamic series. |
| `--patch D H W` | whole volume | The size of a 3D patch. A patch larger than the volume is cut to the volume. |
| `--overlap` | `0.5` | Overlap of neighbouring patches, as a fraction of the patch. The step is `max(1, round(patch * (1 - overlap)))` on each axis. |
| `--dc {hard,soft}` | none (or the weight's own) | Data consistency after the network. Needs raw data that the weight can use. |
| `--uncertainty {mc-dropout,weight-noise,tta}` | off | Also write a standard deviation map. See [uncertainty](uncertainty.md). |
| `--samples` | `8` | Runs for `--uncertainty`. |
| `--deidentify` | off | DICOM output: empty direct identifiers. |
| `--force` | off | Run although the setting does not match. |
| `--modality`, `--task`, `--dim`, `--sampling`, `--domain`, `--dtype`, `--coils`, `--pattern`, `--param` | none | The setting you expect (see "The setting check"). |

### Output paths

- With **one input** and an `--output` that ends in `.nii`, `.nii.gz` (NIfTI), `.npy` or `.mat` (to match the input format), the result
  is that file. Otherwise `--output` is a folder, and the file is `<subject>.nii.gz` in it, where the subject is the input file name
  without extension (`.npy` and `.mat` keep their own extension).
- With **several inputs**, give a folder. A file name would receive all of them:
  `sim/small.h5 and simall/sub01.h5 would both be written to two.nii.gz: run them with different --output`.
  Two inputs with the same file name (from different folders) stop the command in the same way.
- A DICOM input gives a folder `<output>/<series pseudonym>/` with `IM00001.dcm`, ... The output name is not used as a file name.
- Nothing is ever overwritten. Before any computation, every output (and `_std` file) is checked:
  `rec.nii.gz exists, and nothing is overwritten`. A DICOM series folder that already has files stops the run the same way.
- A NIfTI output is `float32` with the header of the input, if there was one.
- The output extension must fit the input format; for an NPY input, `--output rec.nii.gz` would be taken as a folder name.

## Data consistency

`--dc` puts the measurements back into the reconstruction after the network. It needs raw data that the weight can use: with an
image input, `infer` stops before it runs anything:
`--dc needs raw data that this weight can use, and small.nii.gz has none`.

| Mode | What it computes |
| --- | --- |
| `hard` | Keeps the network's estimate **only where nothing was measured**. Cartesian: `F^-1 (y + (1 - M) F out)`, where `M` is the sampling mask, `y` the measured k-space and `out` the network output. Radial, as in the ReconResNet paper: a NUFFT of the output on the fully sampled trajectory, the measured spokes replaced by the data, then a density-compensated adjoint. MRI operators with a mask or a NUFFT only; for any other operator it stops and says `use soft`. |
| `soft` | `argmin_x  gamma/2 * |A x - y|^2 + 1/2 * |x - out|^2` with `gamma = 1`. It works for any linear operator and only moves the estimate towards the data. |

With measurement noise, `hard` copies the noisy samples exactly and `soft` does not. A complex result of the data consistency is
turned into a magnitude if the weight works on magnitudes.

On the phantom run (6-epoch weight, one simulated volume, noise 25 dB), the root mean square error against the phantom was 0.170
without data consistency, 0.115 with `hard` and 0.132 with `soft`. This is one volume on phantoms; it only shows that the option
changes the result. The JSON of that run has `"data_consistency": "hard"`.

If the weight's own `config.json` has a `dc` entry, it is used when you give no `--dc`; `--dc` replaces it. With `--uncertainty`, the
data consistency is part of every run (from the code; the combination `--uncertainty weight-noise --dc hard` ran).

## Patches and overlap

A 3D network gets a whole volume by default. If the volume does not fit in memory, give `--patch`:

```bash
patternenhancer infer --weight sr-weight --input lr8.nii.gz --output sr_patch.nii.gz --size 16 16 16 --patch 8 8 8 --overlap 0.25
```

```text
sr_patch.nii.gz
```

Patches start on a regular grid with the step above; the last patch on each axis is moved back so that it ends at the volume
border. Overlapping outputs are averaged with a weight that is largest in the middle of each patch (a Hann window plus 1e-3), so
no seams are visible. With `--overlap 0` neighbouring patches only touch. 2D weights ignore `--patch` (they work slice by slice), and
so do raw 3D samples.

## Dynamic series and models with a prior

A 4D NIfTI or NPY file is a time series `(T, D, H, W)` (`T` is the last file axis in NIfTI). The network `ddos-unet` is a
prior-based model: it takes the result of the **previous time point** as a second input, and the first time point takes a
static scan. Give the static scan with `--prior`, on the grid of one volume of the series:

```bash
patternenhancer infer --weight dyn-weight --input series.nii.gz --prior static.nii.gz --output dyn_out.nii.gz
```

```text
dyn_out.nii.gz
```

`series.nii.gz` had 4 time points of `(8, 16, 16)` voxels (phantom, rolled in time), and the output had the same shape. Each time point is
reconstructed in turn, so the work cannot be spread over time points. The static scan is scaled so that its maximum equals that of the
first time point (the two scans have unrelated intensity scales). Without `--prior`:

```text
ValueError: this network needs a static scan as first prior, on the grid of the series
```

A 4D input and a network that is not `ddos-unet`: each time point is reconstructed alone, and `--prior` is ignored. A `--prior` of another
shape than the input stops the run: `--prior has the grid (...), the input (...)`.

For a **static** volume, `--prior` is the second input of a weight with two inputs (for example the other contrast, on the same grid).
It is used slice by slice for 2D weights and patch by patch for 3D ones. For MR the prior is rescaled to the maximum of the input
(each MR image is relative to its own maximum, as in training); for a weight with a fixed HU window it is used as it is.
`--prior` belongs to one input: with several `--input` files `infer` stops (`--prior belongs to one input: run the others by
themselves`). With raw data from a weight that reconstructs from its own measurements, `--prior` is refused: give the initial image as
a NIfTI file instead.

Simulated dynamic samples (an `.h5` of `simulate` with `dim` ending in `+t`) are only for checks and are refused: give the
low-resolution series as a 4D NIfTI file.

## Super-resolution: output geometry

Three kinds of weights increase the resolution. The output geometry differs.

| Kind | Input | Output grid |
| --- | --- | --- |
| Image-space MR weights (`sr-image`, `sr-kspace`: `unet3d`, ...) | An interpolated image, or a low-resolution image to refine | The **same grid** as the input, unless you give `--size`. |
| the same, with `--size D H W` | The input is first interpolated (trilinear) to this grid over the same field of view | `D x H x W`, with the new spacing and affine. |
| CT with a `sr-ct` or `sr-ct-fourier` operator (thick slices to thin slices) | A thick-slice volume in HU, as a scanner gave it | A finer grid defined by the operator, over the same field of view. |

Example, `--size` with the `sr-image` phantom weight (`docs/examples/unet3d-sr-image-3d.yaml`). The input has 8 voxels of 4 mm per axis:

| File | Shape | Voxel size (mm) | Origin of the affine (mm) |
| --- | --- | --- | --- |
| `lr8.nii.gz` (input) | 8 x 8 x 8 | 4 x 4 x 4 | 0, 0, 0 |
| `sr_out.nii.gz` with `--size 16 16 16` | 16 x 16 x 16 | 2 x 2 x 2 | -1, -1, -1 |
| `sr_nosize.nii.gz` (no `--size`) | 8 x 8 x 8 | 4 x 4 x 4 | 0, 0, 0 |

The field of view is the same; the origin moves back by half the change in voxel size, so that the new first voxel starts where the
old one started. **Without `--size` nothing is made larger**: the network only filters the input.

For `sr-ct` weights (the photon-counting CT models; see [photon-counting CT](pcct.md)) the grid follows from the operator in the
weight: the slice increment of the training (here 1.6 mm) and the in-plane voxel size. A phantom run with a small recipe (HR voxels of
0.4 mm, slices of 1.6 mm, 3 epochs):

| File | Shape (file axes H, W, D) | Voxel size (mm) | Origin on the slice axis (mm) |
| --- | --- | --- | --- |
| `thick.nii.gz` (input) | 24 x 24 x 8 | 0.4 x 0.4 x 1.6 | 0 |
| `srct_out.nii.gz` | 24 x 24 x 32 | 0.4 x 0.4 x 0.4 | -0.6 |

The origin moves by `-(1.6 - 0.4) / 2`: the first thin voxel begins where the first thick slice began. `--patch` is then the size of a patch
on the **fine** grid (default: that of the training); it is rounded to a multiple of 8 and of the grid ratio, and patches are blended as
above. The thin grid is the same with and without `--patch` in this run. Rules and errors:

- The slice increment of the input must be the one of the training (within 5 %), because the operator was built for it:
  `ValueError: the slices are 1 mm apart; this model is for 1.6 mm`.
- The in-plane voxel size may differ from the training by up to 25 % without a warning; beyond that a warning names both. The operator
  is rebuilt for your voxel size.
- The ratio of the two grids must be simple (`LR samples lie ... HR voxels apart: patches need a simple ratio`).

The weights of the phantom runs have no quality; the numbers above only show the geometry.

## DICOM

Input: one **series** per folder, CT or MR. The reader sorts the slices by position, takes the spacing from the positions (not from `SliceThickness`),
converts to HU or stored units, and **refuses**: several series in one folder, other modalities, slices that differ in orientation or
matrix size, duplicate positions, missing slices and unequal spacing. Enhanced multi-frame files are accepted.

Output: a **new derived series** in `<output>/<series pseudonym>/` (the pseudonym is `ser-` and 12 hex digits made from the series UID):

| Tag | Value |
| --- | --- |
| `SeriesInstanceUID`, `SOPInstanceUID` | New. The study UID and the frame of reference are kept. |
| `ImageType` | `DERIVED`, `SECONDARY` |
| `SeriesNumber` | The input's plus 1000 |
| `SeriesDescription` | `AI-processed, research use only: <old description>` (at most 64 characters) |
| `DerivationDescription` | `AI-processed with patternenhancer, weights: <id>, SHA-256 <12 digits>` |
| `ReferencedSeriesSequence` | The input series |
| `ContentDate`, `ContentTime` | The time of the run |
| Geometry | `ImagePositionPatient`, `ImageOrientationPatient`, `PixelSpacing`, `SliceThickness`, `SliceLocation` from the output volume (so a super-resolved series has its own grid) |
| Pixels | 16-bit unsigned; `RescaleSlope` is 1 if the range of the data is between 1000 and 65535, otherwise range/65535; `RescaleIntercept` is the minimum. Window tags and pixel padding are removed. |

It never writes into the input folder, never over an existing `IM*.dcm`, and needs finite real data. The JSON file is written beside the series folder
(`<output>/<series pseudonym>.json`). An example, a synthetic MR series of 12 slices (written with a short script; no patient data):

```bash
patternenhancer infer --weight my-weight --input dicom_in/series1 --output dicom_out
```

```text
dicom_out/ser-9a5b83db828f
```

### `--deidentify`

Without it, the new series keeps **all** header data of the input, including the patient name. `--deidentify` empties the direct identifiers
of the basic profile: a list of patient, physician, institution, date and description tags, **every** person name, date and time at any depth of the
header, and private tags. The patient name and ID are replaced by a pseudonym (`sub-` and 12 hex digits: SHA-256 of the patient ID,
or an HMAC when `PATTERNENHANCER_PSEUDONYM_KEY` is set). Result on the synthetic series:

| Tag | Input | Output without `--deidentify` | Output with `--deidentify` |
| --- | --- | --- | --- |
| `PatientName` | a name | the same name | `sub-11c47747d69a` |
| `PatientID` | an ID | the same ID | `sub-11c47747d69a` |
| `PatientBirthDate` | a date | the same date | empty |
| `StudyDate` | a date | the same date | empty |
| `InstitutionName` | a name | the same name | empty |
| `SeriesDescription` | `T1 demo` | `AI-processed, research use only: T1 demo` | `AI-processed, research use only` |
| `DeidentificationMethod` | none | none | `patternenhancer basic profile subset` |
| `PatientIdentityRemoved` | none | none | `NO` (see below) |
| `StudyInstanceUID` | a UID | kept | kept |

The UIDs are **kept** on purpose, so that the series stays linked to its study. Text burnt into the pixels is not found. If the input
does not say `BurnedInAnnotation = NO`, `infer` warns and sets `PatientIdentityRemoved` to `NO`:

```text
UserWarning: BurnedInAnnotation is not NO: text in the pixels is not removed, PatientIdentityRemoved=NO
```

`--deidentify` is a subset of the basic profile. It is **not enough** to release data. Details and the rest of the rules are in
[patient data](../patient-data.md). The option applies to DICOM output only.

## Intensity scaling

You do not rescale the input yourself. The weight's `config.json` has a `norm` setting that says how intensities go into the network
and come out again; `infer` returns the image **in the units of the input**.

| `norm` | Input to the network | Used by |
| --- | --- | --- |
| `input` | Divided by the peak of the initial image of each slice (each patch, for 3D); the output is multiplied back | most new recipes |
| `legacy` | Divided by the maximum of the **whole volume** of the initial image (the NCC1701 convention); the published ReconResNet weights | older weights, weights with a sigmoid |
| `window` | `(x - low) / (high - low)` with a fixed window, for example HU | CT weights |
| `none` | Nothing | |

Details that matter:

- A 2D weight sees one slice at a time, but gets the maximum of the **volume** for `legacy`, so all slices of a volume have one scale.
  (`explain` uses the maximum of the slice, not of the volume.)
- With raw data and `legacy`, the output scale is set from the measurements, by a least-squares fit of `y` to the operator applied
  to the output.
- A file of `simulate` stores the volume divided by its maximum (`x_max`); `infer` multiplies the result by it again, so the output is in the
  units of the volume that you simulated from. For CT, `simulate` stores attenuation in 1/mm and `infer` converts the output back to HU.
  The uncertainty map is converted without an offset.
- MR images from the scanner need no scaling. If your weight has `norm: none`, the input must be in the range of the training data.
- A weight trained on one kind of contrast and given another gives numbers in the input's unit, but not an image you can trust. The
  setting check cannot see the contrast.

## The JSON beside each result

For `rec.nii.gz`, `rec.nii.gz.json` (the output path plus `.json`):

```json
{
  "patternenhancer": "0.1.0",
  "weight": "reconresnet/my-weight",
  "weight_sha256": "dbfcbe1bf6499973b057c120f980a1bb011ff167ee083392dab3550573049603",
  "weight_licence": "",
  "trained_setting": {
    "modality": "mri",
    "task": "recon",
    "dim": "2d",
    "sampling": "cartesian",
    "pattern": "varden1d",
    "domain": "image",
    "dtype": "real",
    "coils": "single",
    "params": {"fraction": 0.3, "mask_file": "1DVarden30"}
  },
  "requested_setting": {},
  "setting_mismatch_forced": false,
  "data_consistency": null,
  "use": "research use only"
}
```

| Key | Meaning |
| --- | --- |
| `patternenhancer` | The version of the package. |
| `weight` | The id of the weight on its card. |
| `weight_sha256` | The full hash of `model.safetensors`. The first 12 digits are the pin for `@`. |
| `weight_licence` | The licence of the weight (the licence of its training data), empty if the card has none. |
| `trained_setting` | The setting on the card of the weight. |
| `requested_setting` | The axes that you put on the command line. `{}` if none: nothing was checked. |
| `setting_mismatch_forced` | `true` if `--force` ran a weight whose setting did not match. |
| `data_consistency` | `"hard"`, `"soft"`, or `null`. It is `null` when the run did not use measurements. If the run used measurements without `--dc`, it shows the data consistency stored in the weight (or `null`). |
| `use` | Always `research use only`. |
| `uncertainty` | Only with `--uncertainty`: `{"method": ..., "samples": N}`. `samples` is the number you asked for; for `tta` the real number of runs can be smaller. |

The JSON does not record the input file, `--prior`, `--patch`, `--overlap`, `--size` or the device. Keep your command line with the
result. A DICOM output has the weight id and hash in
`DerivationDescription` as well.

## Errors you may meet

| Message | Cause and action |
| --- | --- |
| `unknown weight 'x': see patternenhancer list, give its folder, or add the folder ...` | The id is not found. Give the folder, or put its parent on `PATTERNENHANCER_WEIGHTS_PATH`. |
| `... is here, but not the version with hash ...` | No folder with this id has this hash. |
| `model.safetensors has hash ..., expected ...` | The file changed, or is damaged. Fetch it again. |
| `<id> was trained for {...}, not for {...}` | The setting you gave does not match. Use another weight, [finetune](finetune.md), or `--force`. |
| `<path> exists, and nothing is overwritten` | Choose a new `--output`. |
| `<a> and <b> would both be written to <file>` | Several inputs and a file name. Use a folder. |
| `--dc needs raw data that this weight can use, and <input> has none` | `--dc` with an image input, or a weight that cannot use the raw data. |
| `<id> reconstructs <input> from its own measurements, where --prior has no place` | `--prior` with raw data. |
| `<id> needs measurements (k-space or sinograms) that fit it; this file has only an image` | A primal-dual or Fourier network with an image input. Give raw data. |
| `this network needs a static scan as first prior, ...` | A dynamic `ddos-unet` without `--prior`. |
| `the slices are X mm apart; this model is for Y mm` | A `sr-ct` weight with the wrong slice increment. |
| `tta turns images: ...`, `an uncertainty needs at least two samples` | See [uncertainty](uncertainty.md). |
| `... holds N series ...; point at one series folder` | A DICOM folder with several series. |
| `refusing to write into the input folder` | The DICOM output is inside the input series folder. |
| `warning: ... cannot use these raw data (N coils): it gets the coil-combined image of the file` | A multi-coil file and a single-coil weight. |
| `ModuleNotFoundError: ismrmrd` | ISMRMRD raw files need the optional `ismrmrd` package (the `raw` extra). |

Errors that are not about the command line (for example an unknown weight) end in a Python traceback; the message is its last line.

## Combine with other features

- [uncertainty](uncertainty.md): `--uncertainty` and `--samples`.
- [evaluate](evaluate.md): compare a folder of outputs with a folder of ground truth. The `.json` and `_std` files are skipped.
- [explain](explain.md) and [profile](profile.md) take a weight in the same forms.
- [launch](launch.md): `patternenhancer launch -- infer ...` runs the same command on a cluster.
- [patient data](../patient-data.md): rules for DICOM from patients.

## Limits

- Only research use; no clinical use.
- `infer` reconstructs; it does not check that the contrast, field strength or anatomy of your data match the training data. The setting
  axes are the only check, and you must give them.
- The measurements are used through the operator stored in the weight. Another trajectory, matrix size or coil layout may need a new weight
  or a fine-tuned one.
- 3D raw data are reconstructed as one volume; they are not patched.
- Several time points of a dynamic series are processed one after the other.
- Not tested with real patient DICOM, enhanced multi-frame DICOM, or non-Cartesian multi-coil files.
