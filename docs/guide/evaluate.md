# Evaluate

`patternenhancer evaluate` compares reconstructions with their ground truth. For every subject it computes SSIM, PSNR, RMSE and
NRMSE (and magnitude and phase metrics for complex images), summarises them overall and by subgroup, and, if you give a second set
of predictions, tests the difference between the two sets with a paired Wilcoxon signed-rank test **across subjects**. This page
gives the exact definition of every number, how files are paired, every output file and every option, and a complete comparison of
two models on phantoms. Research use only.

```bash
patternenhancer evaluate --pred out_strong --gt gt --output ev_strong
```

```text
 by group metric  n_subjects      mean       sd    median       q25       q75
all   all   ssim           8  0.629471 0.022353  0.629064  0.615737  0.645629
all   all   psnr           8 15.435932 0.269278 15.418474 15.272539 15.583392
all   all   rmse           8  0.169051 0.005501  0.169471  0.166281  0.172336
all   all  nrmse           8  0.169194 0.005235  0.169471  0.166281  0.172336
```

These are phantom numbers (eight random-ellipse subjects, a network trained for 6 epochs on phantoms). They show that the command
works; they say nothing about quality on real data. `out_strong/` holds one reconstruction per subject (made with
[infer](infer.md)) and `gt/` the ground-truth volumes, both with the file names `sub01.nii.gz` ... `sub08.nii.gz`.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--pred` | required | A file, or a folder of files, with the predictions. |
| `--gt` | required | A file, or a folder of files, with the ground truth. Paired with `--pred` by file name. |
| `--output` | required | The folder for the CSV, JSON and figures. It is created if needed. Files in it are overwritten without a message. |
| `--mask` | none | A file or folder of masks with the same shape as the volumes. See "Masks". |
| `--meta` | none | A CSV with a `subject` column and any columns that describe the subjects (scanner, contrast, anatomy, ...). |
| `--by` | none | Comma-separated columns of `--meta` to summarise by, for example `scanner,contrast`. Needs `--meta`. |
| `--compare` | none | A second folder (or file) of predictions for the same subjects. Adds the paired test. |
| `--data-range` | per subject | A number: the `data_range` of SSIM, PSNR and NRMSE for all subjects. Default: the maximum of the absolute ground truth of each subject. For CT, give the HU span. |

## How files are paired

- The subject name is the file name without `.nii.gz` or `.nii`. **Other extensions are kept:** `sub01.npy` is the subject
  `sub01.npy`, and does not match `sub01.nii.gz`. Use NIfTI for both sides.
- In a folder, every file is a subject, except files that end in `.json` (the provenance files of `infer`) and in `_std.nii.gz`
  (the uncertainty maps of [uncertainty](uncertainty.md)). Sub-folders are ignored, so a DICOM series folder is not read. A
  DICOM series folder that you pass directly would give one "subject" for each slice file. Convert DICOM to NIfTI first.
- Every prediction needs a ground truth, and, with `--mask`, a mask. Extra ground truth files are ignored. Otherwise the
  command stops:
  `no ground truth for: sub01.h5, sub02.h5, ...` (this one happens if you point `--pred` at the simulated HDF5 files instead of at
  the reconstructions).
- If `--pred` and `--gt` are both single files, they are paired even when their names differ.
- A complex prediction against a real ground truth is replaced by its magnitude.
- All data are read with the project's readers ([file formats](data-formats.md)): the volume is `(slices, H, W)`. Prediction
  and ground truth must have the same shape: `shapes differ: (12, 32, 32) and (...)` otherwise.

## The metrics

All metrics are computed on the whole volume of one subject, never slice by slice and then pooled, except the slice mode of SSIM.

| Metric | Definition (`Engineering/metrics/__init__.py`) |
| --- | --- |
| `ssim` | Mean structural similarity (below). |
| `psnr` | `10 log10(data_range^2 / MSE)`, with the MSE over all voxels of the volume (or of the mask). |
| `rmse` | `sqrt(mean(abs(pred - gt)^2))`, in the unit of the data (HU for CT). |
| `nrmse` | `rmse / data_range`. The mask does not change `data_range`. |

### SSIM

The fixed definition for new work (the code calls it the definition for new benchmarks):

- a Gaussian window of 11 voxels with sigma 1.5, `K1 = 0.01`, `K2 = 0.03`, population covariance (not the sample covariance);
- implemented with `skimage.metrics.structural_similarity(..., gaussian_weights=True, sigma=1.5, win_size=11,
  use_sample_covariance=False, data_range=data_range, full=True)`;
- without a mask the map is **cropped by 5 voxels on every spatial border** (half the window) before it is averaged;
- with a mask, the mean of the (uncropped) SSIM map over the voxels where the mask is non-zero;
- `data_range` is given explicitly (below).

**3D or slice.** SSIM is a 3D mean over the volume when **every** ground-truth volume that takes part has all three dimensions of at
least 11 voxels. If one volume has fewer (for example 8 slices), all subjects switch to `slice`: SSIM is computed on each 2D slice
along the first axis and averaged. The mode is the same for all subjects, and for both sets in a `--compare`, so that the sets are
comparable. It is written as `ssim_mode` in `metrics.json`. Eight-slice volumes of the phantom run gave `"ssim_mode": "slice"`.

**Data range.** No windowing, clipping or normalisation is done. `--data-range` (default: the maximum of the absolute ground truth
of the subject) is the only scale. Choose it so that a number means the same for all subjects:

- for images normalised to a maximum of 1, the default is about 1;
- for CT in HU, a data range equal to the maximum of the ground truth is wrong when the minimum is -1000. Give the span, for
  example `--data-range 4095` for a [-1024, 3071] window. If you want a soft-tissue SSIM, clip prediction and ground truth to that
  window **before** you call `evaluate`; the command never does it.

With `--data-range 1.0` instead of the default, the means of the phantom run changed from 0.629471 to 0.629499 (SSIM) and from
15.435932 to 15.443697 (PSNR), because the maximum of some phantoms is below 1.

### Masks

`--mask` gives the region of interest of the real metrics: a volume of the same shape; every non-zero voxel is inside. RMSE and
PSNR use the voxels inside; SSIM is the mean of the SSIM map inside; NRMSE uses RMSE inside divided by `data_range`. With the
phantom mask (voxels above 0.05):

```bash
patternenhancer evaluate --pred out_strong --gt gt --mask masks --output ev_mask
```

```text
 by group metric  n_subjects      mean       sd    median       q25       q75
all   all   ssim           8  0.600766 0.010014  0.600170  0.596505  0.609184
all   all   psnr           8 19.006481 0.351041 19.002248 18.732283 19.230773
all   all   rmse           8  0.112103 0.004659  0.112179  0.109088  0.115716
all   all  nrmse           8  0.112198 0.004522  0.112179  0.109270  0.115716
```

For complex data, the mask is
**only** the mask of the phase metrics.

### Complex images

If the ground truth is complex, `ssim`, `psnr`, `rmse` and `nrmse` are replaced by:

| Metric | Definition |
| --- | --- |
| `mag_ssim` | SSIM (as above) of the magnitudes `abs(pred)`, `abs(gt)`, without a mask. |
| `mag_psnr`, `mag_rmse` | PSNR and RMSE of the magnitudes, without a mask. |
| `phase_rmse` | `sqrt(mean(angle(pred * conj(gt))^2))` inside the phase mask, in radians. The angle is the wrapped phase difference. |
| `phase_ssim` | The mean of two numbers: the mean of the SSIM map of `cos(phase)` and of `sin(phase)`, each inside the phase mask, with `data_range = 2`. It does not depend on phase wrapping. |

The phase mask is the `--mask` if you give one, otherwise `abs(gt) > 0.1 * max(abs(gt))`. Phase outside the mask is noise. A complex pair
(phantom image with a random phase, plus complex noise) gave:

```text
 by group     metric  n_subjects      mean  sd    median       q25       q75
all   all   mag_ssim           1  0.986131 NaN  0.986131  0.986131  0.986131
all   all   mag_psnr           1 32.317279 NaN 32.317279 32.317279 32.317279
all   all   mag_rmse           1  0.024218 NaN  0.024218  0.024218  0.024218
all   all phase_rmse           1  0.050624 NaN  0.050624  0.050624  0.050624
all   all phase_ssim           1  0.710257 NaN  0.710257  0.710257  0.710257
```

`metrics.json` has a definition for `mag_ssim`, `phase_rmse` and `phase_ssim`; `mag_psnr` and `mag_rmse` have an empty text there
(they are defined above).

### Metrics in Python only

These functions are in `patternenhancer.Engineering.metrics` and are not columns of the CSV. They take NumPy arrays or tensors.

| Function | What it gives |
| --- | --- |
| `uqi(pred, gt)` | The universal quality index of Wang and Bovik with **one global window** over the whole array (not the sliding 8 x 8 window of `sewar`). `4 cov(p, g) mean(p) mean(g) / ((var(p) + var(g)) (mean(p)^2 + mean(g)^2))`. |
| `roi_metrics(pred, gt, labels, data_range)` | `{label: {rmse, nrmse, bias, mae, n}}` for every non-zero label of an integer mask. `bias` is the mean of `pred - gt`. |
| `hu_accuracy(image, labels, nominal)` | `{label: {mean, sd, bias}}` of the image in each label, against the nominal value of that label (`{label: HU}`). |
| `nps_2d(rois, pixel_mm)` | The noise power spectrum of homogeneous ROIs `(N, h, w)`, in HU^2 mm^2, with the mean of each ROI removed. Returns `(nps, fy, fx)`. |
| `nps_radial(rois, pixel_mm)` | `(frequency in 1/mm, NPS)`: the 2D NPS averaged over rings. |
| `mtf_from_edge(esf, pixel_mm)` | `(frequency, MTF)` from an edge spread function: derivative, Tukey window (0.5), FFT, normalised to 1 at zero, corrected for the width of the difference. The profile should reach at least 1.5 times the FWHM of the blur beyond the edge on both sides. |
| `mtf_from_disc(image, pixel_mm, oversample=4, half_width_mm=None)` | `(frequency, MTF)` from a uniform disc on a uniform background (2D). The edge profile is the radial profile about the centroid of the disc. |
| `ssim_legacy(definition, pred, gt, data_range=1, percentile=None)` | SSIM as an old repository computed it. Definitions: `ncc1701`, `ncc1701-median`, `pdunet`, `conebeam`, `superres` (`LEGACY_SSIM` describes each). Use it only to compare with a published number. |

```python
from patternenhancer.Engineering import metrics as M
M.uqi(p, gt)                                      # 0.6279 for the first phantom reconstruction
M.roi_metrics(p, gt, labels, 1.0)                 # {1: {'rmse': 0.194, 'nrmse': 0.194, 'bias': -0.174, 'mae': 0.174, 'n': 1179}, 2: ...}
M.ssim_legacy("ncc1701", p, gt), M.ssim_legacy("pdunet", p, gt)   # 0.6001 and 0.4102 on the same pair
```

The same pair of phantom volumes has the fixed SSIM 0.638 (3D) and 0.565 (slice mode): the definitions give different numbers for the
same images. This is why a published SSIM is comparable only when its definition is known.

## Subgroups

```bash
patternenhancer evaluate --pred out_strong --gt gt --meta meta.csv --by scanner,contrast --output ev_by
```

`meta.csv`:

```text
subject,scanner,contrast
sub01,A,T1
sub02,A,T1
...
sub08,B,T2
```

Every predicted subject needs a row (`subjects without a row in the meta csv: ...`); extra rows are ignored. A column in `--by` that is
not in the CSV stops the command (`--by columns not in the meta csv: site`), and `--by` without `--meta` too (`--by needs --meta`).
The printed table is always the overall one. The subgroups are in `summary.csv`:

```text
          by group metric  n_subjects       mean        sd     median        q25        q75
0        all   all   ssim           8   0.629471  0.022353   0.629064   0.615737   0.645629
...
4    scanner     A   ssim           4   0.626387  0.015626   0.629064   0.622887   0.632564
5    scanner     A   psnr           4  15.545597  0.279696  15.514854  15.323613  15.736838
...
12  contrast    T1   ssim           4   0.636444  0.015652   0.635667   0.626482   0.645629
```

`n_subjects` counts the subjects with a number for that metric; `sd` is the sample standard deviation (divisor n - 1) and is `NaN`
for one subject; `q25` and `q75` are the quartiles with linear interpolation (the pandas default). No test is done between
subgroups.

## Compare two models

The test is a **paired Wilcoxon signed-rank test across subjects**. A pair is the same subject reconstructed by two models. Slices
of one subject are not independent samples, so the test never works on slices, and at least **6 subjects** are needed: with fewer,
even the most extreme result cannot give a two-sided p below 0.05. With fewer the command stops and says so.

A complete example: two networks of different training length, same data. Everything runs on a CPU in a few minutes.

```bash
# 1. Eight phantom subjects in gt/ (sub01.nii.gz ... sub08.nii.gz, 12 slices of 32 x 32): see the quick start for the code.
# 2. Two weights, trained for 6 and 1 epochs
patternenhancer train --config docs/examples/reconresnet-2d-varden1d30.yaml --output my-weight
patternenhancer train --config docs/examples/reconresnet-2d-varden1d30.yaml --output weak-weight --trainer.max_epochs=1
# 3. Simulate the undersampled data once, reconstruct with both weights
patternenhancer simulate --config docs/examples/reconresnet-2d-varden1d30.yaml --input gt --output simall
patternenhancer infer --weight my-weight   --input simall/sub0{1,2,3,4,5,6,7,8}.h5 --output out_strong
patternenhancer infer --weight weak-weight --input simall/sub0{1,2,3,4,5,6,7,8}.h5 --output out_weak
# 4. Evaluate and compare
patternenhancer evaluate --pred out_strong --gt gt --compare out_weak --output ev_cmp
```

```text
metric  n_subjects  median_difference  statistic        p  p_holm
  ssim           8           0.352377        0.0 0.007812 0.03125
  psnr           8           2.521417        0.0 0.007812 0.03125
  rmse           8          -0.057275        0.0 0.007812 0.03125
 nrmse           8          -0.057275        0.0 0.007812 0.03125
 by group metric  n_subjects      mean       sd    median       q25       q75
all   all   ssim           8  0.629471 0.022353  0.629064  0.615737  0.645629
...
```

How to read the table (`comparison.csv`):

| Column | Meaning |
| --- | --- |
| `metric` | The metric. |
| `n_subjects` | The subjects that both sets share. Only these are used. |
| `median_difference` | The median over subjects of `first - second`, where first is `--pred` and second is `--compare`. A positive SSIM or PSNR means that `--pred` is better, a positive RMSE or NRMSE that it is worse. Here the 6-epoch weight is better on every metric. |
| `statistic` | The Wilcoxon statistic, `min(W+, W-)` of `scipy.stats.wilcoxon` with its default settings (two-sided, zero differences dropped). 0.0 means that all eight differences have the same sign. |
| `p` | The p-value of that test. With 8 subjects the smallest possible two-sided value is 2 / 2^8 = 0.0078, which is what you see here. |
| `p_holm` | `p` after the Holm-Bonferroni correction over the metrics of this table (4 here, 5 for complex data): sort the p-values, multiply the smallest by 4, the next by 3, ..., take the running maximum, cap at 1. |

Things to know:

- **The correction covers the metrics of one comparison only.** If you compare several models, or look at several subgroups, correct
  across those yourself. The command does not test subgroups.
- SSIM, PSNR, RMSE and NRMSE are strongly related, so Holm over them is conservative. Here every metric is at the minimum 0.0078,
  and Holm turns that into 4 x 0.0078 = 0.03125.
- If all differences are zero (for example you compare a set with itself), the table shows `statistic` `NaN`, `p` 1.0 and `p_holm` 1.0.
- The subjects in common are the file names that both sets have. `--compare` must also have a ground truth for each of its subjects.
- Both sets use the same SSIM mode, the same `--data-range` and the same mask.
- If the comparison stops (fewer than 6 subjects: `only 5 subjects in common: at least 6 are needed for a paired Wilcoxon test, and it is
  across subjects, never slices`), `per_subject.csv`, `summary.csv` and the box plots are already written; `comparison.csv` and
  `metrics.json` are not.
- A p-value says that the two sets differ in this sample. It does not say that the difference matters, and it is no replacement for a
  test set that the models have never seen.

## Output files

| File | Content |
| --- | --- |
| `per_subject.csv` | One row per subject: `subject`, the metrics, then the columns of `--meta`. |
| `summary.csv` | `by`, `group`, `metric`, `n_subjects`, `mean`, `sd`, `median`, `q25`, `q75`: the overall rows (`all`) and every subgroup of `--by`. |
| `comparison.csv` | With `--compare`: the table above. |
| `metrics.json` | The definitions that were used: `data_range` (the text `maximum of the ground truth` or your number), the definition of every metric, the test, the summary statistics, `ssim_mode` and, with `--compare`, the two folders. |
| `box_<metric>.png` | One box plot per metric, all subjects, with the subjects as dots. |
| `box_<metric>_<column>.png` | With `--by`: one box plot per metric and column, one box per group, with `n` under it. |

`per_subject.csv` of the subgroup run:

```text
subject,ssim,psnr,rmse,nrmse,scanner,contrast
sub01,0.642469,15.335586,0.171088,0.171088,A,T1
sub02,0.628866,15.287692,0.172034,0.172034,A,T1
sub03,0.619332,15.227080,0.173239,0.173239,B,T1
```

Keep `metrics.json` with your results: it is the record of how the numbers were made.

## Two single files, and the reproduction table

Two single files need no common name:

```bash
patternenhancer evaluate --pred out_strong/sub01.nii.gz --gt gt/sub02.nii.gz --output ev_single
```

This gives one subject (SSIM 0.205 here: it compares two different phantoms). With one subject there is no standard deviation (`NaN`),
and no comparison is possible.

`patternenhancer.TenForward.reproduction` checks published numbers (`Cargo/reproduction.yaml`, shown on the
[reproduction page](../reproduction.md)). It is Python only: `fill(rows, results)` takes `results`, a dict from a row id to the
`per_subject.csv` of an `evaluate` run, sets `observed` to the **mean over subjects of the row's metric**, and sets `status` to
`met` if `abs(observed - target)` is within the row's tolerance (`abs`, or the reported standard deviation `sd`), else `not met`.
Rows without a result stay `not run`; an unknown row id raises `KeyError: 'no such row: ...'`. `save(rows, path)` writes the YAML.

```python
from patternenhancer.TenForward import reproduction as R
rows = R.load()                                    # the table of the package
out = R.fill(rows, {"reconresnet-oasis-volumes-varden1d-30-ssim": "ev_strong/per_subject.csv"})
row = next(r for r in out if r["id"] == "reconresnet-oasis-volumes-varden1d-30-ssim")
print(row["status"], row["observed"])              # not met 0.6294709778186605  (phantom numbers; target 0.986)
R.save(out, "my-reproduction.yaml")                # a new file; do not overwrite the package table
```

`fill` reads the `ssim` column of `per_subject.csv`, which is the fixed definition above. A row whose `ssim_definition` names an
old definition needs a CSV with that definition: compute it with `ssim_legacy` and write a CSV with a `subject` and an `ssim` column.

## Errors you may meet

| Message | Action |
| --- | --- |
| `no files in <folder>` | The folder has no file (or only `.json` and `_std` files). |
| `no ground truth for: ...` | A predicted subject has no file of that name in `--gt`. Check the extensions and the names. |
| `no mask for: ...` | With `--mask`, every predicted subject needs a mask. |
| `shapes differ: (...) and (...)` | The prediction and ground truth have different grids. Resample first. |
| `--by needs --meta`, `--by columns not in the meta csv: ...`, `subjects without a row in the meta csv: ...` | See "Subgroups". |
| `only N subjects in common: at least 6 are needed ...` | The paired test needs 6 or more subjects. |

## Limits

- Metrics describe the match to a ground truth under one definition. They do not describe diagnostic quality. SSIM and PSNR can rise
  when an image becomes smoother or when a small lesion disappears.
- No windowing or clipping is applied. Compare only numbers that have the same `data_range`.
- The ground truth should be the image that the data were simulated from, or a reference scan on the same grid. A misregistered
  reference gives low scores for a perfect reconstruction.
- The numbers of this page are from phantoms. The `ssim_mode` and the data range decide what a number means: report them.
