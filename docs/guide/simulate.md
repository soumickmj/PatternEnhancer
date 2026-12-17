# Simulate

Research use only. Not a medical device.

`patternenhancer simulate` turns fully sampled MRI volumes, CT volumes, or high-resolution images into training pairs on disk: the ground truth `x`, the measurements `y`, the initial image `x0` and the per-sample operator parameters (mask, trajectory, views, coil maps), one checked HDF5 file per subject, plus a `manifest.json` that records how everything was made. The simulation uses the `model:` and `recipe:` sections of a recipe, so the pairs match what training would draw on the fly. The same code path serves both. This page covers the command, every sampling pattern, the noise definition, synthetic phase and coil maps, motion, how the simulation avoids the inverse crime, the built-in checks, and the output files.

## A first example

A Cartesian recipe that undersamples with a variable-density 1D mask and adds noise at 25 dB. The input is a small phantom volume `mri.nii.gz` (six 32 by 32 slices); the recipe is `docs/examples/reconresnet-2d-varden1d30.yaml` of the repository.

```bash
patternenhancer simulate --config docs/examples/reconresnet-2d-varden1d30.yaml --input mri.nii.gz --output sim_cart
```

```text
sim_cart/mri.h5
```

`sim_cart/manifest.json` (shortened):

```text
"seed": 1701, "count": 1, "device": "cuda",
"samples": [{"file": "mri.h5", "subject": "mri", "input": "mri.nii.gz", "input_sha256": "f4cde706...",
  "operator": {"type": "cartesian", "img_size": [32, 32]}, "fine": 1, "shape": [6, 1, 32, 32],
  "checks": {"adjoint_error": [1.07e-07, 1.07e-07], "requested": [0.3, 0.3], "sampled": [0.25, 0.25],
             "x0_scale": [0.99999982, ...], "x0_mean_over_x_mean": [1.0638, ...],
             "model_mismatch": [0.0, 0.0], "noise_level": [0.0301, ...]}}]
```

The file holds `x`, `y`, `x0` and `params/mask` for the six slices, see [data formats](data-formats.md#the-projects-hdf5-sample). `sampled` is 0.25 for the requested 0.3 because the 1D variable-density mask moves in steps of whole lines and is allowed to fall up to 25 % short (see [the checks](#built-in-checks)).

Train on the result with the data set `measurements` (`{type: measurements, root: sim_cart}`), or run `infer` on `sim_cart/mri.h5`. `infer` never shows the ground truth to the network.

## Command options

| Option | Default | Meaning |
| --- | --- | --- |
| `--config` | required | Recipe name or YAML file. Uses `recipe.setting` and `model.physics`, `pattern`, `noise`, `fine`, `legacy`, `phase`, `coils`. A recipe with a `base` inherits from it. |
| `--input` | required | One or more volume files, DICOM series folders, or folders of them (searched recursively, one DICOM series per folder). |
| `--output` | required | A new folder. It is refused if it already holds a `manifest.json`. |
| `--seed` | `1701` | Base seed. Every slice of every volume gets its own seed derived from it. |
| `--count` | `1` | Simulations per volume, each with its own mask and noise. Files are then `<subject>_sim0.h5`, `<subject>_sim1.h5`, ... |
| `--device` | GPU if there is one, else `cpu` | `cuda`, `cuda:1` or `cpu`. The same seed gives other noise on another kind of device. |

The recipe's `recipe.setting.dim` is `2d` (the default when it is left out), `3d`, `2d+t` or `3d+t`. A modality is needed too: `recipe.setting.modality` (`mri` or `ct`) or the DICOM `Modality` of the input. The smallest recipe that works (saved here as `mc.yaml`; the other recipes below are written the same way, with the file name in the command):

```yaml
recipe:
  setting: {modality: mri, task: recon, dim: 2d}
model:
  physics: {type: multicoil}
  pattern: {type: random, accel: 4}
  noise: {type: gaussian, snr_db: 30}
  phase: {}
  coils: {coils: 4}
```

`physics.img_size` may be left out: each volume then gives its own size. With a size in the recipe, a volume of another size is refused.

What is simulated by `dim`: `2d` makes one sample per slice along the first axis, stacked in one file; `3d` simulates the whole volume as one sample; `2d+t` and `3d+t` take 4D volumes `(T, D, H, W)`.

## Sampling patterns

The `pattern` of the recipe makes the per-sample parameters of the operator from a seed. Masks act on the last two axes of the image; axes before them (depth, time) share one mask. `fraction` is the part of k-space that is sampled and must be between 0 and 1. The output of each row was checked with 64 by 64 images (256 by 256 for `fixture`).

| `type` | Parameters (default) | Gives | Notes |
| --- | --- | --- | --- |
| `varden1d` | `fraction`, `amplitude` (0.5), `axis` (0) | `mask` | Gaussian density of whole lines, plus a fully sampled centre. `axis` 0: rows, 1: columns, 2: both with half the budget each. Measured: 0.297 for `fraction: 0.3`. |
| `highfreq` | `fraction`, `amplitude` (0.5), `axis` (0) | `mask` | Density that grows towards the edges. Cannot reach every fraction: `fraction: 0.3` on 64 by 64 gave `this density samples 29.14% of k-space at most`. |
| `uniform` | `step`, `axis` (0) | `mask` | Every `step`-th line plus a few centre lines. Deterministic, the fraction follows from `step`: 0.359 for `step: 4` on 64 lines. |
| `equispaced` | `accel`, `centre` (0.08), `axis` (1) | `mask` | As in fastMRI: equispaced lines outside a fully sampled block of `centre` of the lines; total `n / accel` lines. Measured 0.250 for `accel: 4`. |
| `random` | `accel`, `centre` (0.08), `axis` (1) | `mask` | As in fastMRI: random lines and a fully sampled centre, exactly `round(n / accel)` lines. Measured 0.250. |
| `centre` | `fraction`, `keep` (`square`) | `mask` | Only the centre of k-space, as large as fits in `fraction`. `keep`: `square`, `ratio` (the image's aspect ratio), `percent` (the same number of lines off every side). |
| `varden2d` | `fraction`, `amplitude` (0.5), `centre` (0.005) | `mask` | Gaussian density in 2D and a fully sampled disc. Measured 0.299 for 0.3. |
| `varden2d-v0` | `fraction` | `mask` | The old MRUnder Gauss mask with a fixed 20-pixel core. On small images the core alone can exceed the fraction: `the fully sampled centre alone is 83.08% of k-space`. |
| `poisson` | `fraction`, `centre` (0.005), `slope` (4.0), `pool` | `mask` | Variable-density Poisson disc with exactly `round(fraction * H * W)` samples. `pool: n` draws one of `n` fixed masks, each made at first use and kept in memory; use it for long trainings, because making a mask is slow. |
| `fixture` | `name` | `mask` or `om` | A stored legacy mask or trajectory from `Cargo/masks` (for example `1DVarden30`, `Radial30spGA`). The mask size must equal the image size. |
| `dynamic` | `frame` | `mask` with a time axis | A different mask of the pattern `frame` for each time point of `(T, ..., H, W)`. Not for operators that take a trajectory. |
| `golden-angle` | `spokes`, `offset` (0.0) | `om` | Radial spokes at the golden angle (111.246 degrees). `n = max(H, W)`: each spoke has `2n` samples. |
| `equidistant` | `spokes`, `offset` (0.0) | `om` | Radial spokes spread evenly over 180 degrees. |
| `spiral` | `arms`, `turns` (8.0), `offset` (0.0) | `om` | Archimedean spiral arms from the centre to the edge of k-space; fully sampled when `arms * turns >= n / 2`. |
| `full` | `n_angles`, `arc` | `angles` | All views, in degrees, evenly over `arc`. |
| `sparse-view` | `n_angles`, `arc`, `every` | `angles` | Every `every`-th view. |
| `limited-angle` | `n_angles`, `arc`, `degrees`, `start` (0.0) | `angles` | `degrees` of contiguous views from `start`. |
| `limited-view` | `n_angles`, `arc`, `indices` or `count` | `angles` | The given view indices, or `count` random ones. Give exactly one. |
| `choice` | `patterns` (list of pattern configs) | one of them | Draws one pattern for each sample, for a model that must handle several. They must suit the same operator. |
| `which` | `n` | `which` | A random integer below `n`, for the operator `one-of`. |
| `motion` | `segments` (8), `degrees` (3.0), `translation` (3.0), `axis` | none | Not a sampling pattern: see [Motion](#motion). Used without `physics`. |

Which parameters go with which operator is in [operators](operators.md). For the view patterns the angles in the table are `view index * arc / n_angles`: `sparse-view` with `n_angles: 36`, `arc: 360`, `every: 4` gives 9 views at 0, 40, 80, ... degrees, and `limited-angle` with `arc: 180`, `degrees: 90`, `start: 30` gives 18 views from 30 degrees. `limited-view` with `indices: [0, 5, 9]` gives 0, 50 and 90 degrees. Spokes are `golden-angle` 10 spokes on a 64 by 64 image: `om` of shape `(2, 1280)`.

Impossible requests are refused when the first sample is made:

```text
ValueError: fraction must be between 0 and 1, not 1.2
ValueError: the fully sampled centre alone is 12.50% of k-space, more than the 2.00% asked for
KeyError: "unknown pattern 'nope'; known: centre, choice, dynamic, equidistant, ..."
```

The same seed always gives the same mask on the same device. The `poisson` pattern, the 2D and 1D variable-density patterns and the others draw from a generator seeded with the sample's seed.

## Noise

Noise is added to the measurements `y` after the noise-free simulation. The `noise` entry of the recipe has a `type`:

| `type` | Parameters | What it does |
| --- | --- | --- |
| `gaussian` | exactly one of `snr_db` or `sigma` | White Gaussian noise, complex for complex data, on the sampled entries only. |
| `ct` | `I0`, `sigma_e` (0.0) | Transmission noise of line integrals: Poisson counts with `I0` photons per ray, electronic noise of `sigma_e` counts, at least one count left. |
| `ct-image` | `sigma` (HU), `pixel_mm` (1.0), `nps` | Gaussian noise on a CT image in HU, correlated in the plane when `nps` is given. `nps: {peak: f}` is the ramp times a Gaussian with its maximum at `f` cycles/mm (the form of filtered back-projection); `nps: [frequencies, values]` is a measured spectrum, zero beyond its last frequency. `None` gives white noise. |

`snr_db` is defined the same way for every operator: `sigma = RMS(x) * 10^(-snr_db / 20)`, where `RMS(x)` is the root mean square of the ground-truth image of that sample and `sigma` is the standard deviation of the noise per sample of `y`. With an orthonormal transform and full sampling this is also the noise per pixel of the image, for one coil and for coil maps with root-sum-of-squares 1. For complex data it counts both parts, so the magnitude image has `sigma / sqrt(2)`. For super-resolution it is the noise per voxel of the low-resolution image. Undersampling does not change it. Magnitude images of noisy complex k-space are Rician by themselves.

!!! note
    In a radial image the density compensation makes the noise blue and scales it. The code documents the noise per pixel at 256 by 256 as 0.46 `sigma` for fully sampled radial data (512 spokes of 512 samples), 1.34 `sigma` for 60 golden-angle spokes and 1.95 `sigma` for 30. 25 dB on IXI T1 is a signal-to-noise ratio of about 40 in the tissue of the fully sampled magnitude image.

`ct-image` belongs on the low-resolution image. With `sr-ct-fourier` the noise is drawn on the LR image, then encoded into the Fourier domain. `pcct calibrate` can measure `sigma` and the spectrum from real data, see [pcct](pcct.md). The noise is a stationary one and independent from slice to slice.

## Phase

Magnitude-only MRI cannot train a complex model. `phase: {}` in `model:` gives each sample a smooth synthetic phase, and `x` becomes complex.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `order` | `2` | Highest order of the random polynomial (coil and eddy-current phase). |
| `polynomial` | `pi` | Largest phase of that polynomial, radians. |
| `b0` | `1.0` | Largest phase of a smooth random field (B0 inhomogeneity), radians. |

A random constant phase is added as well. Images that are already complex are left alone. The manifest-side flag is `synthetic_phase: true` in the file's `meta`. Use an operator that takes complex images (`cartesian`, `multicoil`, `nufft`, `stack-of-stars`).

## Coils

`coils: {coils: 8, radius: 1.5}` in `model:` simulates new birdcage-style coil maps (root-sum-of-squares 1) for every sample, with a seeded random rotation and displacement of the coils; `radius` is relative to half the field of view. The maps are stored in `params/coil_maps`. Maps that come with the data (the `fastmri` data set) replace the simulated ones. Use it with `multicoil`, or `nufft` for multi-coil radial data. A single-coil operator refuses it with a `KeyError` on `coil_maps`. To estimate maps from real data, see ESPIRiT in [operators](operators.md#multi-coil-mri-and-coil-maps).

The recipe above, run on the phantom:

```bash
patternenhancer simulate --config mc.yaml --input mri.nii.gz --output sim_mc2
```

```text
sim_mc2/mri.h5
```

The file has `x` `(6, 1, 32, 32)` complex64 (synthetic phase), `y` `(6, 4, 32, 32)` complex64, `x0` `(6, 1, 32, 32)`, `params/coil_maps` `(6, 4, 32, 32)` and `params/mask` `(6, 1, 32, 32)`. The checks gave `sampled` 0.25 for the requested 0.25.

## Motion

For the task `moco` the recipe has no `physics`, and the pattern is `motion`. The patient is assumed to move `segments - 1` times during a Cartesian scan. Phase-encode lines are acquired in order and split at random moments; each segment sees the image rotated by up to `degrees` and shifted by up to `translation` pixels per axis. The segment that holds the centre of k-space has the pose of `x`, so the truth stays aligned with the corrupted image.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `segments` | `8` | Number of segments, from 1 to the number of phase-encode lines. |
| `degrees` | `3.0` | Largest rotation per segment. |
| `translation` | `3.0` | Largest shift per segment and axis, in pixels. |
| `axis` | drawn | Phase-encode axis, `-2`, `-1` or left out to draw it. |

```yaml
recipe:
  setting: {modality: mri, task: moco, dim: 2d}
model:
  pattern: {type: motion, segments: 4, degrees: 3.0, translation: 3.0}
```

```bash
patternenhancer simulate --config motion.yaml --input mri.nii.gz --output sim_motion
```

```text
sim_motion/mri.h5
```

The file has `x` and `x0` `(6, 1, 32, 32)` float32, and no `y` and no `params`: `x0` is the magnitude of the corrupted image, as a scanner shows it. There is no operator, so the manifest has `"operator": null` and no checks.

## Avoiding the inverse crime

If you simulate measurements with exactly the operator that the network uses, the task is too easy: the network learns to invert a discretisation, not a scanner. `simulate` therefore does two things.

- **CT and image-space operators** (`ct-parallel`, `ct-fan`, `ct-cone`, `sr-image`, `sr-ct`, ...) measure an image on a grid `fine` times finer than their own grid. `fine` is a `model:` entry and defaults to `2.0`. The finer image is made by smooth interpolation (bicubic, trilinear in 3D) with a correction so that its sub-voxels average to the original voxels exactly, so the interpolation does not blur. The manifest records the value used in `fine`.
- **Fourier operators** (`cartesian`, `cartesian3d`, `multicoil`, `nufft`, `stack-of-stars`, `sr-kspace`) simulate from `x` itself. `x` is band-limited, so its k-space samples are exact, and a finer grid would change nothing (sinc) or only blur. `identity` has no grid at all. The manifest shows `fine: 1` for these.

Set `fine: 1` to switch the finer grid off for CT. `legacy: true` means no noise and the model's own operator everywhere; use it only to reproduce published numbers. The check `model_mismatch` measures how far the finer simulation is from the model's operator (limit 5 %).

For CT the pixel size of the images should be the operator's `pixel_spacing`; `simulate` warns when they differ by more than 1 %:

```text
warning: ct16.nii.gz: pixels of 2 mm, simulated as 1 mm
```

## Built-in checks

Every chunk of eight slices is checked before it is written. If a check fails, `simulate` stops with `check failed, nothing written for this volume`; files of earlier volumes stay. The checks use the noise-free measurements. Slices without any signal skip them. Values go into the manifest as `[lowest, highest]` over the chunks.

| Check (manifest names) | What it tests | Limit | A failure means |
| --- | --- | --- | --- |
| finite | `x`, `y`, `x0` contain no `nan` or `inf`. | none allowed | The volume or the operator produced invalid numbers: look for `nan` in your volume, or for a division by zero in a custom operator. |
| adjointness (`adjoint_error`) | `<Ax, u>` equals `<x, A*u>` for random weights `u` on the measurements. Skipped for the legacy magnitude `sr-kspace`. | relative error at most 0.005 | `A_adjoint` is not the transpose of `A`. Unrolled networks and data consistency would be wrong. For `ct-cone` it can fail, see below. |
| sampling (`requested`, `sampled`) | The part of k-space, the part of the views, or the number of spokes that the pattern delivered, against the request. | within 5 % of the request plus one line (25 % for `varden1d` and `highfreq`) | The pattern does not do what its configuration says. Patterns whose fraction follows from a rule (`uniform`, spirals) only report `sampled`. |
| scaling (`x0_scale`, `x0_mean_over_x_mean`) | In measurement space: the initial image of the noise-free measurements `y`, measured again, predicts data of the same size, `<y, A(init(y))> / <y, y>`, relative to the operator's gain. | 0.8 to 1.25 (more for limited-angle: times `arc / degrees`; times 2 for parallel beam with signal at the edge) | `x0` has the wrong brightness: missing density compensation or a wrong unit. `legacy_dcf: shifted` only warns, because that ramp over-weights the image on purpose. |
| round trip (`model_mismatch`, `noise_level`) | The simulation against the model's operator applied to `x`; the noise against the one asked for. | mismatch at most 0.05; with `snr_db`, noise within 0.8 to 1.2 of the wanted size | The finer-grid simulation and the operator disagree by more than 5 %: wrong `pixel_spacing`, geometry, or sizes. A noise failure means the noise was not drawn at the requested level. |

`noise_level` (the relative size of the noise) and `x0_mean_over_x_mean` are reported and not limited. Values from the runs above:

| Run | Operator and pattern | `adjoint_error` | `sampled` / `requested` | `x0_scale` | `model_mismatch` |
| --- | --- | --- | --- | --- | --- |
| `sim_cart` | `cartesian`, `varden1d` 0.3 | 1.1e-07 | 0.25 / 0.3 | 1.000 | 0.0 |
| `sim_radial` | `nufft`, `golden-angle` 12 spokes | 9.8e-10 | 12 / 12 | 1.014 | 0.0 |
| `sim_ct` | `ct-fan`, `sparse-view` every 4 | 0.0 | 0.25 / 0.25 | 1.014 | 0.0125 |
| `sim_cone2` | `ct-cone`, `sparse-view` every 4 | 1.5e-03 | 0.25 / 0.25 | 0.961 | 0.035 |
| `sim_sr` | `sr-ct`, blur only | 0.0 | none | 0.998 | 0.0028 |
| `sim_mc2` | `multicoil`, `random` accel 4 | 9.9e-08 | 0.25 / 0.25 | 0.988 | 0.0 |

A check that fails stops the run with a message of this form (`<value>` and the limits come from the check):

```text
<input>: check failed, nothing written for this volume: the relative adjoint error is <value>, allowed is 0 to 0.005
```

## More examples

### Radial

```bash
patternenhancer simulate --config docs/examples/reconresnet-2d-radial.yaml --input mri.nii.gz --output sim_radial --device cpu
```

```text
sim_radial/mri.h5
```

The operator is `nufft` with 12 golden-angle spokes on 32 by 32 slices. `y` is `(6, 1, 768)` complex64 (12 spokes of 64 samples), `x0` the density-compensated adjoint `(6, 1, 32, 32)` complex64, and `params/om` the trajectory `(6, 2, 768)` in radians per pixel. The checks: `requested` 12, `sampled` 12, `x0_scale` 1.014.

### CT, sparse-view fan beam

```bash
patternenhancer simulate --config docs/examples/pd-unet-ct-fan-sparse-view.yaml --input ct.nii.gz --output sim_ct --device cpu
```

```text
sim_ct/ct.h5
```

`ct.nii.gz` is a phantom in the range -1000 to 500. The recipe has `fine: 2`, so the line integrals come from a 64 by 64 grid; the manifest records `"fine": 2`. The volume is converted to attenuation in 1/mm (`units: 1/mm` in `meta`, with negative values clamped at zero) because the operator is a projector. `y` is `(6, 1, 48, 9)` (48 detectors, 9 of 36 views), `x0` is the filtered back-projection `(6, 1, 32, 32)`, and `params/angles` has shape `(6, 9)`. The checks: `requested` 0.25 and `sampled` 0.25, `model_mismatch` 0.0125.

### CT, cone beam

The shipped recipe `docs/examples/pd-unet-ct-cone-sparse-view.yaml` (operator `ct-cone`, 24 views, every 4th kept, `fine: 2`) on a 16 by 16 by 16 phantom in the range -1000 to 500. It needs the extra `patternenhancer[cone]` and a CUDA GPU.

```bash
patternenhancer simulate --config docs/examples/pd-unet-ct-cone-sparse-view.yaml --input ct16b.nii.gz --output sim_cone2 --device cuda
```

```text
sim_cone2/ct16b.h5
```

`x` is `(1, 16, 16, 16)` in 1/mm, `y` is `(1, 24, 6, 24)` (channel, detector rows, 6 views, detector columns), `x0` is the FDK reconstruction `(1, 16, 16, 16)` and `params/angles` has shape `(6,)`. The adjoint of the cone-beam operator is not exact, and the check shows it: `adjoint_error` is 0.0015 here, against the limit 0.005 (see the limits below).

### Super-resolution

`sr-kspace` keeps the centre of k-space of a 3D volume. Image sizes are taken from the volume, so no `img_size` is needed (the recipe `docs/examples/unet3d-sr-kspace-3d.yaml` fixes it to 16 cubed and would fail with `images of (6, 32, 32), the recipe's operator is for (16, 16, 16). Leave img_size out of model.physics to take it from each volume`). The recipe:

```yaml
recipe:
  setting: {modality: mri, task: sr, dim: 3d}
model:
  physics: {type: sr-kspace, factor: 2}
  noise: {type: gaussian, snr_db: 40}
```

```bash
patternenhancer simulate --config sr-kspace.yaml --input mri.nii.gz --output sim_sr3d2
```

```text
sim_sr3d2/mri.h5
```

The volume `(6, 32, 32)` becomes one 3D sample: `x` `(1, 6, 32, 32)`, `y` `(1, 3, 16, 16)` real (half the matrix on every axis) and `x0` `(1, 6, 32, 32)`, the sinc interpolation of `y`. The manifest has `"operator": {"type": "sr-kspace", "factor": 2, "img_size": [6, 32, 32]}`.

For CT thick-slice super-resolution, `sr-ct` with `ct-image` noise gives the pairs; the run `sim_sr` above used `docs/examples/reconresnet-ct-mtf-blur.yaml` (`blur: {mtf50: 0.35}`, `fine: 2`) and measured `x0_scale` 0.998.

For 2D images, `sr-image` resamples every slice to half the size:

```yaml
recipe:
  setting: {modality: mri, task: sr, dim: 2d}
model:
  physics: {type: sr-image, factor: 2}
  noise: {type: gaussian, snr_db: 40}
```

`y` is `(6, 1, 16, 16)` for `x` `(6, 1, 32, 32)`. This operator is image-space, so the simulation uses the default `fine: 2.0` (the manifest says `"fine": 2.0`) and the check `model_mismatch` is 0.0076.

### Dynamic MRI

For a time series use `dim: 2d+t`, a 4D input `(T, D, H, W)` and the pattern `dynamic`, which draws a different mask of the pattern `frame` for each time point:

```yaml
recipe:
  setting: {modality: mri, task: recon, dim: 2d+t}
model:
  physics: {type: cartesian}
  pattern: {type: dynamic, frame: {type: random, accel: 4}}
  noise: {type: gaussian, snr_db: 30}
```

```bash
patternenhancer simulate --config dyn2d.yaml --input dyn4d.nii.gz --output sim_dyn --device cpu
```

```text
sim_dyn/dyn4d.h5
```

The input was a NIfTI file of shape `(32, 32, 3, 4)` (H, W, D, T). Each of the 3 slices is one sample with a time axis after the channel axis: `x` and `y` are `(3, 1, 4, 32, 32)`, and `params/mask` is `(3, 1, 4, 32, 32)`, a different mask for each of the 4 time points. The checks passed with `sampled` 0.25.

### Several simulations per volume

`--count 2 --seed 7` makes `mri_sim0.h5` and `mri_sim1.h5`, each with its own masks and noise; the seeds depend on the file's path relative to the input, the simulation number, the slice and `--seed`, never on the other files.

```bash
patternenhancer simulate --config sr2d.yaml --input mri.nii.gz --output sim_sr2d --count 2 --seed 7
```

```text
sim_sr2d/mri_sim0.h5
sim_sr2d/mri_sim1.h5
```

## Output files

| File | Content |
| --- | --- |
| `<output>/<subject>.h5` | One sample per volume (`<subject>_sim<i>.h5` with `--count` above 1). `subject` is the name of the input file without extension, or the pseudonym of a DICOM series. Two inputs with the same name get `_2`, `_3`, ... |
| `<output>/manifest.json` | Written after every file, so an interrupted run leaves a valid manifest of what exists. |

`manifest.json` has these keys:

| Key | Content |
| --- | --- |
| `patternenhancer`, `commit` | Version, and the commit of the source tree (ending in `-dirty` if files were changed; `null` without a checkout). |
| `packages` | Versions of `torch`, `numpy`, `scipy`, `deepinv`, `torchkbnufft`, `astra-toolbox`, `h5py`, `nibabel`, `pydicom`, where installed. |
| `recipe`, `setting` | Recipe name (or file stem) and its setting. |
| `simulation` | The `physics`, `pattern`, `noise`, `fine`, `legacy`, `phase`, `coils` entries that were used. |
| `seed`, `count`, `device` | The options. |
| `samples[]` | For each file: `file`, `subject`, `input` (path relative to the input folder), `input_sha256` (a file, or all files of a folder), `modality`, `operator` (with `img_size`), `fine`, `seeds` (one per slice), `shape` (of `y`, or of `x0` for motion), `checks`. |

The file layout is in [data formats](data-formats.md#the-projects-hdf5-sample). Inputs with CT in HU are converted for projection operators, and MRI is divided by its volume maximum (`meta["x_max"]` keeps the factor).

## Errors and what to do

| Message | Cause and fix |
| --- | --- |
| `<recipe> has no model.physics, so there is nothing to simulate` | The recipe has no operator. Add `model.physics`, or use the `motion` pattern. |
| `<output> already holds a simulated set; choose a new folder` | Nothing is overwritten. Use a new folder. |
| `no volumes in ...` | The input is empty or has no supported files. |
| `the recipe says modality X, the file Y` / `modality None` | Set `recipe.setting.modality`, or check the DICOM modality. |
| `images of (...), the recipe's operator is for (...)` | The recipe fixes `img_size`. Remove it to take the size from each volume. |
| `shape (...), but the recipe is 2d` | The volume has the wrong number of axes for `dim`, for example 4D data with `dim: 2d`. |
| `the volume is empty` | An MRI volume with maximum 0. |
| `check failed, nothing written for this volume: ...` | See [the checks](#built-in-checks). |
| `ImportError: ct-cone needs astra-toolbox` | Install `patternenhancer[cone]` and use a CUDA GPU. |

A run that fails before the first file leaves an empty output folder behind. That is harmless: only a folder that holds a `manifest.json` is refused, an empty one is reused.

## Limits

- `ct-cone` needs ASTRA and a CUDA GPU. Its adjoint is not exact, so the adjointness check (limit 0.005) is close to its limit for it: 0.0015 for the shipped example above. Another small test geometry (detector of 24 by 24 pixels of 1 mm, source 60 mm and detector 40 mm from the axis, every 2nd of 24 views) gave 0.0061 and stopped the run. The full-size geometry `pd-unet-cone` (128 cubed) was not run here.
- The noise is stationary and independent from slice to slice. Real CT noise grows towards the centre of the body.
- The `poisson` pattern is generated in Python; the source gives 0.3 s for 128 by 128 and 0.4 to 1.5 s for 256 by 256 (not measured here). Use `pool` for long trainings.
- Results depend on the device: the same seed on CPU and GPU gives different noise.
- Motion is rigid, in plane, and Cartesian only.
