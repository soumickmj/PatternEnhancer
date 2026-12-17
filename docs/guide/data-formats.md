# Data formats

Research use only. Not a medical device.

This page says which file formats the package reads and writes, in which axis order the data arrive, how complex data are handled, what the project's own HDF5 sample files contain, which data set class reads which format during training, and how intensities are normalised. It ends with DICOM output and `--deidentify`. Everything that reads a file goes through one function, `io.read`, so `train`, `simulate`, `infer`, `evaluate` and your own scripts all see the same thing.

## A first example

```python
from patternenhancer.Engineering.datasets import io

volume = io.read("volume.nii.gz")
print(volume.format, tuple(volume.data.shape), volume.data.dtype, volume.spacing)
written = io.write(volume.with_data(volume.data * 0.5), "out/")    # a folder: the file gets the subject's name
print(written)
```

```text
nifti (8, 48, 64) torch.float32 (2.0, 1.5, 1.0)
out/volume.nii.gz
```

The file here has the array shape `(48, 64, 8)` (H, W, D) and voxels of 1.5 by 1.0 by 2.0 mm. `io.read` returns a `Volume` with the slice axis first. `io.write` writes in the format the volume was read from, and never overwrites a file.

## The Volume

Every reader returns the same object.

| Field | Meaning |
| --- | --- |
| `data` | Tensor `(D, H, W)`, or `(T, D, H, W)` for time series. A 2D `.npy` array becomes `(1, H, W)`. `H` and `W` are the in-plane axes in the file's own order. Real data are `float32`; complex data stay `complex64`. |
| `affine` | 4 by 4 matrix of the file, for the file's own axis order. Written back unchanged. |
| `spacing` | Voxel size in mm, `(D, H, W)`. |
| `format` | `nifti`, `npy`, `mat`, `h5`, `fastmri`, `ismrmrd` or `dicom`. |
| `meta` | Dictionary: `subject` (always), and for DICOM `modality`, `manufacturer`, `model`, `kernel`, `slice_thickness`, `series_uid`. |
| `extra` | Measurements that come with the file: `y`, `mask`, `om`, `coil_maps`, `x0`, `prior`, ... |
| `source` | What the writer needs to write the input's format (NIfTI header, DICOM template). |

`volume.with_data(tensor)` makes a copy with other pixels but the same geometry, so a reconstruction can be written in the format and on the grid of its input. For super-resolution, also set `affine` and `spacing` of the copy to the new grid.

## Formats

`io.read(path)` asks each format in turn whether it accepts the path, and the first that does reads it. If none does you get `ValueError: no reader for a.txt; known formats: h5, fastmri, dicom, ismrmrd, mat, nifti, npy`.

| Format | Read | Write | Accepted when |
| --- | --- | --- | --- |
| NIfTI | yes | yes | name ends in `.nii` or `.nii.gz` |
| NPY | yes | yes | suffix `.npy` |
| MAT | yes | yes | suffix `.mat` (MATLAB v5, or v7.3 which is HDF5) |
| HDF5, project sample | yes | yes | `.h5` or `.hdf5` with the attribute `patternenhancer` |
| fastMRI | yes | no | `.h5` or `.hdf5` with a dataset `kspace` |
| ISMRMRD raw | yes (extra `raw`) | no | `.h5`, `.hdf5` or `.mrd` with `dataset/data` and `dataset/xml` |
| DICOM CT and MR | yes | yes, a new derived series | a folder with DICOM files (searched recursively), one file, or an enhanced multi-frame file |

Writing to a read-only format raises `NotImplementedError`. Raw data written by `infer` as an image come out as NIfTI.

### Axis order and orientation

The third axis of a NIfTI or MAT array is the slice axis and is moved to the front. The package does not reorient or resample: the affine stays as it is and `H` and `W` stay as stored.

| Format | File axes | In memory | `spacing` from |
| --- | --- | --- | --- |
| NIfTI | `(H, W, D)`, or `(H, W, D, T)` | `(D, H, W)`, or `(T, D, H, W)` | the three voxel sizes of the header |
| NPY | already `(D, H, W)` or `(T, D, H, W)` | same, a 2D array gets a leading axis of 1 | not stored: `(1, 1, 1)`, identity affine |
| MAT | `(H, W, D)` | `(D, H, W)` | not stored: `(1, 1, 1)`, identity affine |
| HDF5 sample | as stored | as stored | `spacing` dataset |
| fastMRI | `(slices, coils, H, W)` k-space | `data` `(slices, H, W)` | the XML header, else `(1, 1, 1)` |
| DICOM | one slice per file | `(D, H, W)` sorted along the slice normal | the slice positions (not `SliceThickness`) and `PixelSpacing` |

NIfTI orientation example: the voxel `(i, j, k)` of the file is `data[k, i, j]` in memory, and `affine` maps `(i, j, k)` to scanner coordinates. The DICOM reader builds an affine in the same convention (RAS, for the voxel order row, column, slice), so a DICOM series and its NIfTI conversion line up.

### NIfTI

Reads 3D and 4D files, real or complex. A 4D file `(H, W, D, T)` gives `(T, D, H, W)`. `subject` is the file name without `.nii.gz`. The writer takes a file path (name ending in `.nii` or `.nii.gz`) or a folder, in which case the file is `<subject>.nii.gz`. It copies the header of the input (so units and orientation codes survive), sets the data type from the data and resets slope and intercept. An existing file raises `FileExistsError`.

```text
4D complex nifti -> (5, 6, 20, 24) torch.complex64 (3.0, 1.5, 1.5)
written back: (20, 24, 6, 5) complex64 True
```

### NPY and MAT

`.npy` arrays must have 2 to 4 dimensions. `.mat` files must hold exactly one numeric 3D array, or you pick one with `read_mat(path, key)` from `patternenhancer.Engineering.datasets.io.mat`. `io.read` has no `key` argument: with several arrays it raises `ValueError: pass key, the file holds N numeric 3D arrays: [...]`. The MAT writer stores `data` (or the original key) with the slice axis last again. Only 3D arrays are read, so write 4D data as NPY or NIfTI. Both writers refuse to overwrite.

### The project's HDF5 sample

One file is one sample. `patternenhancer simulate` writes these files, and the `measurements` data set and `infer` read them. Every part is optional.

| Name | Kind | Content |
| --- | --- | --- |
| `patternenhancer` | attribute | Integer, format version (1). Tells the reader that this is our file. |
| `meta` | attribute | JSON text: `subject`, the scalars and strings of the input, and what `simulate` adds (below). |
| `x` | dataset | Ground truth, gzip. Real, or complex if a synthetic phase was used. |
| `y` | dataset | Measurements, gzip: complex k-space, sinogram, low-resolution image. |
| `x0` | dataset | Initial image made from `y` by the operator (`init`), gzip. Complex for Fourier operators. |
| `prior` | dataset | A second image used as input (another contrast, the previous time point), gzip. |
| `params/<name>` | datasets | Per-sample operator parameters: `mask` (stored as bool), `angles`, `om`, `coil_maps`, `which`. |
| `affine` | dataset | 4 by 4 float64 of the original volume. |
| `spacing` | dataset | `(D, H, W)` in mm, float64. |

Arrays are stored as they were given. A file from `simulate` for a 2D recipe has a leading slice axis on every array (shown here for a Cartesian run on six 32 by 32 slices):

```text
x        (6, 1, 32, 32) float32
x0       (6, 1, 32, 32) complex64
y        (6, 1, 32, 32) complex64
params/mask (6, 1, 32, 32) bool
affine   (4, 4) float64
spacing  (3,) float64
```

For a 3D recipe the batch axis is removed: `x` is `(1, D, H, W)` and `y` for a super-resolution run is `(1, D', H', W')`.

The `meta` JSON written by `simulate` has, besides the keys of the input file: `units` (`volume maximum`, `HU` or `1/mm`), `x_max` (the factor that was divided out, for MRI), `modality`, `dim`, `slices_first` (true for 2D stacks), `seed`, `seeds` (one per slice), `setting` (the recipe's setting), `synthetic_phase` and `legacy`.

Reading it with `io.read` gives a `Volume` whose `data` is `x` (or `x0` if there is no `x`) and whose `extra` holds `y`, `x0`, `prior` and every entry of `params`. To write one yourself use `write_sample(path, sample, meta=None, affine=None, spacing=None)` from `patternenhancer.Engineering.datasets.io.h5`, with `sample = {"x": ..., "y": ..., "params": {...}}`; it refuses to overwrite (`FileExistsError`). `read_sample(path, index=())` is the inverse; `index` picks one entry of the first axis without reading the rest.

### fastMRI

Files with a `kspace` dataset are read only. `data` is the stored `reconstruction_rss` (or `reconstruction_esc`) as `float32`, or, if there is none, the root sum of squares of the zero-filled images cropped to the image matrix of the header. `extra["y"]` is k-space `(slices, coils, H, W)` as complex; single-coil files get one coil. A `mask` dataset, if present, goes to `extra["mask"]`. Scanner, vendor, acquisition and voxel size come from the `ismrmrd_header` and the attribute `acquisition`. The output of `infer` for such a file has the matrix of the scanner's image, without readout oversampling.

```text
fastmri (2, 48, 48) torch.Size([2, 4, 48, 48]) {'subject': 'file1', 'acquisition': 'CORPD_FBK'}
```

This was a small synthetic file written to follow the layout; no real fastMRI file was used.

### ISMRMRD raw data

Needs the optional `ismrmrd` package, which is imported only when a file is read. `data` is the coil-combined magnitude `(slices, H, W)`. For 2D Cartesian multi-slice data, `extra["y"]` is k-space `(slices, coils, H, W)` with the readout oversampling removed and `extra["mask"]` is the acquired lines. For radial data, `extra["y"]` is `(slices, coils, points)` and `extra["om"]` is the trajectory `(points, 2)` in `[-pi, pi]`. If the file has a noise scan the data are prewhitened. Averages are averaged. Refused with `ValueError`: 3D Cartesian files, several repetitions, contrasts or phases (split the file first), acquisitions without a stored trajectory.

!!! note
    Install the extra `raw` first. The whole file is read into memory.

### DICOM

The reader takes CT and MR series, as a folder, a single file, or an enhanced multi-frame file. It sorts slices by position along the slice normal and gets the slice spacing from the positions. Pixel values become `stored * RescaleSlope + RescaleIntercept` per slice, so CT is in HU. The `subject` is a pseudonym (`sub-` and 12 hex characters, from the patient ID) and `series_uid` a pseudonym of the series, see [patient data](../patient-data.md#pseudonyms).

```text
dicom (6, 32, 40) torch.float32 (2.0, 0.8, 0.8) {'subject': 'sub-53af9bbf9eb4', 'modality': 'CT', 'manufacturer': 'MakerX', 'model': '', 'kernel': 'B30f', 'slice_thickness': 2.0, 'series_uid': 'ser-7b1ae8529b98'}
```

That is a synthetic six-slice series made with `pydicom`; no patient data were used.

The reader refuses a series (all with `ValueError`) that:

| Problem | Message starts with |
| --- | --- |
| holds more than one series | `<path> holds N series` |
| is not CT or MR | `modality '...', only CT and MR are supported` |
| has slices with different orientation, pixel spacing or matrix | `slices differ in orientation, pixel spacing or matrix size` |
| has duplicate slice positions | `duplicate slice positions` |
| has gaps | `N missing slice(s)` |
| has uneven spacing (more than 2 % off the median) | `non-uniform slice spacing` |
| is a multi-frame file that is not an enhanced CT or MR | `only enhanced multi-frame is supported` |

The writer always makes a new derived series on the grid of the volume you give it (`affine`, `spacing`, shape), which may differ from the input grid, for example after super-resolution.

- A new `SeriesInstanceUID` and new instance UIDs; study and frame of reference are kept. Enhanced input becomes classic CT or MR files.
- `ImageType` is `DERIVED`, `SECONDARY`. The series description starts with `AI-processed, research use only:`. `DerivationDescription` names the weight (when `infer` made the series) and `ReferencedSeriesSequence` points to the input series. `SeriesNumber` is the input's plus 1000.
- Pixels are stored as 16-bit unsigned integers with their own slope and intercept. The slope is 1 if the value range is between 1000 and 65535, otherwise range / 65535. The intercept is the minimum. Window settings are removed.
- Files are called `IM00001.dcm`, `IM00002.dcm`, ... in the folder you give.
- It refuses to write into the folder of the input (`refusing to write into the input folder`), to overwrite files (`FileExistsError`), to write complex or non-finite data, and to write a volume that was not read from DICOM (its series is the template).

```text
derived: ['IM00001.dcm', ..., 'IM00006.dcm']
RescaleSlope 0.00604257267109, RescaleIntercept -500.0, ImageType ['DERIVED', 'SECONDARY']
SeriesDescription: AI-processed, research use only: Chest
```

!!! warning
    Without `--deidentify` a derived series keeps all patient data of the input header. Use the option for anything that leaves the place where the data are kept, and read the limits in [patient data](../patient-data.md).

#### `--deidentify`

`patternenhancer infer --deidentify` (in Python `io.write(volume, path, deidentify=True)`) empties direct identifiers: patient, physician, institution and operator names and addresses, dates and times, descriptions, comments, procedure steps, other patient IDs, every person name, date and time at any depth of the header, and private tags. `PatientName` and `PatientID` become the pseudonym, the series description becomes `AI-processed, research use only`, and `DeidentificationMethod` says `patternenhancer basic profile subset`. It is a subset of the DICOM basic profile.

It keeps the UIDs on purpose, so the series stays linked to its study, and it cannot find text burnt into the pixels. If `BurnedInAnnotation` is not `NO` it warns and sets `PatientIdentityRemoved` to `NO`. The run on the synthetic series gave:

```text
UserWarning: BurnedInAnnotation is not NO: text in the pixels is not removed, PatientIdentityRemoved=NO
PatientName 'sub-53af9bbf9eb4', PatientID sub-53af9bbf9eb4, PatientBirthDate '', InstitutionName ''
SeriesDescription: AI-processed, research use only, PatientIdentityRemoved: NO
```

The pseudonym is a plain hash of the patient ID unless `PATTERNENHANCER_PSEUDONYM_KEY` is set, in which case it is an HMAC under that secret. It is not sufficient for release on its own.

## Which data set class reads which format

The data sets are registered by name and built from a mapping `{type: <name>, ...}` in the `data:` section of a recipe, see [recipe reference](../recipe-reference.md). `slices`, `patches`, `pairs` and `dynamic` read files through `io.read`; `measurements` and `fastmri` read HDF5 directly.

| `type` | Reads | One item is | Arguments |
| --- | --- | --- | --- |
| `slices` | any format that gives a 3D volume | one 2D slice: `x` `(1, H, W)` | `root`, `slices` `[first, last)`, `mid_n`, `mid_per`, `crop`, `size`, and the common ones below |
| `patches` | the same | a random 3D patch: `x` `(1, d, h, w)` | `root`, `patch_size` (64), `per_volume` (8), `fixed` (false), and the common ones |
| `pairs` | the same, two folders | `x0` from the folder `input`, `x` from the folder `gt`, matched by file name | `input`, `gt` (instead of `root`), `mode` (`slices` or `patches`), and the other arguments of that class |
| `dynamic` | 4D NIfTI, `TP<n>` folders, or static volumes deformed over time | `x` is time point `t`, `prior` is the previous one | `root`, `static`, `split_csv`, `split`, `patch_size`, `noncumulative`, `synthetic`, `seed`, `fixed` |
| `measurements` | project HDF5 samples (from `simulate`) | stored `x`, `y`, `x0`, `prior`, `params`; one item per slice for 2D stacks | `root`, `split_csv`, `split`, `seed` |
| `fastmri` | fastMRI `.h5` | one slice | `root`, `split_csv`, `split`, `slices`, `size`, `seed`, `cached_maps` (64) |
| `phantom` | none: random ellipses | `x` `(1, *size)` | `size`, `length` (16), `seed` (0), `n_ellipses` (8), `window` `[low, high]` |

Common to `slices`, `patches` and `pairs`: `root`, `input_root` (adds `x0` from the file of the same name), `prior_root` (adds `prior`, a second contrast on the same grid), `split_csv`, `split` (`train`), `units` (`max`), `seed` (0), `cache_size` (4 volumes per worker) and `augment` (false).

- **`root`** is a glob, a folder, or one file. A folder is searched for `.nii`, `.nii.gz`, `.npy`, `.mat` and `.h5` files. DICOM series are not found that way: give a glob that matches the series folders, for example `data/dicom/*`. `ValueError: ... needs 3D volumes` appears if a file is not a 3D volume; our 2D-stack samples go to `measurements`, and 4D files to `dynamic`.
- **`split_csv`** is a path, or the name of a file in `Cargo/splits` (for example `ixi-t1`). The columns are `train`, `val`, `test`. A file belongs to the split if one of the names occurs in its file name, as a whole number (`12` does not match `112`). No match gives `FileNotFoundError: no files for ...`.
- **`input_root`** and **`prior_root`** need a file of the same name (any supported extension) for every file in `root` and the same number of slices.
- **`augment`** applies random flips and, for square 2D images, quarter turns, identically to `x`, `x0` and `prior`, as a function of the item's seed and the epoch. Simulation comes afterwards, so a sampling pattern does not turn with the image. It is refused for `measurements` and `fastmri`, because measurements do not turn with the image.
- **Seeds** depend on the file name, the data set `seed` and the item number, never on the file list, so adding files does not change the others.
- Every item is a dictionary with `x` and, depending on the data set, `x0`, `y`, `prior`, `params` and `meta` (`subject`, `slice`, `seed`, `x_max`, `spacing`, ...). The measurements come from the simulator when the data set gives only `x`.

```text
slices   3 items  x (1, 24, 24)    meta: subject vol, slice 2, x_max 0.609, spacing [1.0, 1.0]
patches  2 items  x (1, 4, 16, 16)  meta: origin [4, 4, 12], spacing [2.0, 1.0, 1.0]
measurements 6 items  x, y, x0 (1, 32, 32)  params mask (1, 32, 32)
```

(From `mid_n: 3, crop: [24, 24]` on one 8 by 32 by 32 phantom volume; `patch_size: [4, 16, 16], per_volume: 2`; and the six slices written by `simulate`.)

### `fastmri` in detail

Image, coil maps and k-space share one matrix. For fully sampled files (no `mask`) the item has `x`, the complex image cropped to `size` (default: the size of the file's reconstruction), and for several coils `params["coil_maps"]` from ESPIRiT, with `x` the coil images combined with those maps. For files with a mask the item has `y` `(coils, H, W)` without readout oversampling and `params` with the mask (and maps). The phase-encode axis stays as measured. Everything is divided by the maximum of the volume's reconstruction (the file's `max` attribute, else computed), or, with no reconstruction, by the peak of the slice's own image; the divisor is `meta["x_max"]`.

```text
x (1, 32, 32) complex64, params coil_maps (4, 32, 32), meta {subject, slice, acquisition, x_max, seed}
```

### `dynamic` in detail

Three sources under `root`: folders `.../TP0/vol.nii.gz`, `.../TP1/vol.nii.gz` (a path part named `TP<number>`, ordered by the number); 4D NIfTI files; or, with `synthetic: true` (or a mapping), static volumes that are deformed over time by recursive random elastic deformation with TorchIO. The defaults of `synthetic` are `n_timepoints: 25`, `control_points: 5`, `max_displacement: [5, 20, 20]` (mm), `locked_borders: 2`. `static` is a folder of files named like the subject: a scan before the series, used as the prior of the first time point. `noncumulative` makes the prior always the first volume. Each volume is scaled by its own maximum (`x_max`, `prior_max`). A subject's whole series is loaded into memory.

## Normalisation

Normalisation happens at three places. They are separate on purpose.

| Where | Setting | What it does |
| --- | --- | --- |
| Data set | `units: max` (default) | Divides each volume by its own maximum, so MRI is in [0, 1]. The factor is kept in `meta["x_max"]`. |
| Data set | `units: hu` | Leaves HU alone. Padding is -1000 HU. |
| Data set | `units: mu` | Converts HU to attenuation in 1/mm (`hu2mu`), for CT projection operators. |
| `simulate` | automatic | MRI: divided by the volume maximum (`units: volume maximum`, `x_max` in `meta`). CT: 1/mm for projection operators, HU for image operators. |
| Model | `model.norm` | What goes into the network, see below. |

`model.norm` is one of:

| Value | Meaning |
| --- | --- |
| `input` (default) | The inputs are divided by the peak of `x0`, and the output is multiplied back. The truth is never touched. |
| `legacy` | NCC1701 `divbymaxvol`: `x0` and `x` are each divided by their own volume maximum. For the published weights and for models with a sigmoid output. A data set that already scaled a volume to its maximum says so with `meta["x_max"]` and the normaliser does not divide again. |
| `window` | `(x - low) / (high - low)` with a fixed `model.window: [low, high]`, for HU. `window` is required with this mode and refused with any other. |
| `none` | Nothing. |

At inference, with `legacy` and no `x_max`, `x0` is divided by `meta["x0_max"]`, or by its own peak.

## Errors and what to do

| Message | Cause and fix |
| --- | --- |
| `no reader for <path>; known formats: ...` | The suffix or content is not recognised. Check the extension, and that an HDF5 file has the attribute `patternenhancer` (ours) or the dataset `kspace` (fastMRI). |
| `FileExistsError` on writing | Nothing is overwritten. Choose a new file or folder. |
| `... holds N series` (DICOM) | Point at one series folder, not a whole study. |
| `missing slice(s)`, `non-uniform slice spacing` | The series is incomplete or was resampled unevenly. Fix it before use; the reader does not guess. |
| `refusing to write into the input folder` | Write the DICOM output to a new folder outside the input. |
| `DICOM can only be written from a volume read from DICOM` | The DICOM writer needs the input series as a template. Write NIfTI instead, or read the series with `io.read` first. |
| `this dataset needs 3D volumes` | `slices` and `patches` need `(D, H, W)`. Use `dynamic` for 4D, `measurements` for our samples. |
| `pass key, the file holds N numeric 3D arrays` | A MAT file with several arrays: use `read_mat(path, key)`. |

## Limits

- No resampling or reorientation on reading. Data of two files must already be on the same grid where a recipe needs that (`input_root`, `prior_root`).
- DICOM: CT and MR only; output is real, finite and 3D only.
- The whole volume, and for ISMRMRD the whole file, is read into memory; each worker keeps `cache_size` volumes.
- `--deidentify` is not a full de-identification, see [patient data](../patient-data.md).
