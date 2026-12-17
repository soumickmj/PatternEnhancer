# Known limitations

Read this page before you rely on a number or an image. Research use only.

## Simulated training data

Nearly all models here are trained on pairs made by degrading fully sampled or high-resolution images in software: masking
k-space, projecting and adding noise, resampling. They have not been trained on raw data from scanners, except where a recipe
says so. A real acquisition has coil sensitivities, relaxation during the readout, motion, field imperfections, detector
effects and scatter that the simulation does not have. A model can score well on its own simulation and worse on a real scan.

## Single-coil magnitude origins of the published weights

The 27 published weights come from ReconResNet and 3D U-Net models trained in the NCC1701 line. They work on single-coil
**magnitude** images (IXI, DS6, CHAOS) that were retrospectively undersampled. They know nothing about phase and nothing about
multi-coil data. The `reconresnet-2d-cartesian-multicoil`, `reconresnet-2d-fastmri-multicoil` and
`fourier-pdnet-2d-cartesian-complex` recipes exist, but they have been smoke-tested on phantoms only and have no published weight. The
coil maps of the first are simulated. The second estimates them with ESPIRiT from fully sampled k-space, and has only seen a small
synthetic file in the fastMRI layout.

## Dynamic series

`infer` takes a low-resolution 4D NIfTI series. The dynamic `.h5` samples that `simulate` writes are for checks: they have no prior,
so neither `infer` nor the training of DDoS-UNet can use them. Train with the dataset type `dynamic`.

## Coil maps at inference

ESPIRiT needs a fully sampled centre of at least 8 lines. For non-Cartesian data of several coils the file must hold the maps. 3D
multi-coil k-space works, but the estimate holds coils x coils complex numbers per voxel in memory.

## Inverse crime in legacy recipes

Simulating the measurement with the same operator and the same grid that the reconstruction later uses makes the problem too easy
(the "inverse crime"). The recipes marked `reproduces-paper` copy the original, noise-free simulation, so that published numbers
can be compared. Their results are optimistic for real data. The `tested` recipes avoid it: CT and image-space
super-resolution simulate from a twice finer grid (`fine: 2`) and all add noise. For Fourier operators a finer grid gives the same
k-space, so noise is the only protection there. The `legacy: true` switch in a recipe means the inverse crime is on, and it is
written on the weight card.

## Cone-beam adjoint mismatch

The cone-beam operator uses ASTRA, which projects along rays and back-projects per voxel. The back-projection is not the exact
transpose of the projection. Measured relative mismatch of the two inner products: 3e-5 for non-negative data, 5e-3 for smooth
zero-mean data, 1.5 for white noise. Networks that only use the operator as a layer are fine. Iterative solvers (conjugate
gradient, LSQR) may not converge. All other operators pass the adjointness test with a relative error below 1e-4 in float32.
The cone-beam operator needs a CUDA GPU and has been tested on a single GPU.

## Normalisation: legacy

The published weights need `norm: legacy` (NCC1701 `divbymaxvol`): the input is divided by the maximum of the input volume and the
ground truth by the maximum of the ground-truth volume, so the network learns to output the image relative to the truth's maximum.

- **Training and fine-tuning.** The datasets scale the truth to its volume maximum; the normaliser does not divide it again. The
  maximum of the simulated input volume is not known when a slice is loaded. It is estimated as the ratio of the maxima of this input
  slice and this truth slice. On six IXI volumes with the 30 %, 15 % and 60-spoke patterns, 80 % of the slices were between 0.75 and
  1.5 times the true maximum (the median of a volume between 0.93 and 1.25). The original code used the exact maximum. Without a
  truth (self-supervised training) the peak of each slice is used, and weak slices are then too bright.
- **`infer` on raw data.** The input is divided by the maximum of the whole volume, as in the original. The output is scaled slice by
  slice so that it fits the measurements. Its intensities are those of the data, but a slice with little signal has an uncertain scale.
- **`infer` on images.** There are no measurements, so the output is multiplied by the maximum of the **input** volume. Undersampling
  changes that maximum (in the same six volumes it was 0.50 to 0.66 times that of the truth for the Cartesian patterns, 0.96 to 1.11
  for radial). Use such outputs for structure and SSIM-type comparisons, not for quantitative intensities.

The default `norm: input` multiplies the output back by the peak of the input and never rescales the truth. It avoids the
volume-maximum problem, but it is not what the published weights were trained with.

### The brightest voxels with a sigmoid head

The MRI ReconResNet recipes with `norm: input` end in a sigmoid times the peak of the input, so no output voxel can be brighter than the
brightest input voxel, and noise or streaks at that voxel change the brightness of the whole slice. MRI has no absolute scale, so the
recipes keep the sigmoid. Measured on six IXI T1 volumes (60 slices or patches for each recipe):

| Recipe | peak of input / peak of truth, median (minimum) | object voxels above the cap, median (maximum) |
| --- | --- | --- |
| `reconresnet-2d-cartesian-multicoil` | 0.66 (0.51) | 0.23 % (0.84 %) |
| `reconresnet-3d-cartesian-poisson` | 0.85 (0.53) | 0.01 % (0.05 %) |
| `reconresnet-2d-mri-denoise` | 1.01 (0.96) | 0.00 % (0.01 %) |
| `reconresnet-2d-spiral` | 1.00 (0.98) | 0.00 % (0.01 %) |
| `reconresnet-3d-stack-of-stars` | 1.01 (0.96) | 0.00 % (0.00 %) |
| `reconresnet-2d-radial` | 1.03 (0.95) | 0.00 % (0.01 %) |

The multi-coil recipe loses contrast in the brightest structures (vessels, fat). If they matter, train it with
`--model.arch_args='{"out_act": null, "forwardV": 1}'`. After 1000 steps on two slices that brought the brightest voxels from 0.84 to 1.02
times the truth, at a slightly lower PSNR (38.9 instead of 39.4 dB). The CT recipes use this head: attenuation has an absolute scale.

## CT pixel size

The CT projection recipes resize each slice to 256 x 256 and project it with the pixel size of the geometry file (1 mm), as the PD-UNet
paper did, whatever the pixel size of the data is. Path lengths, and with them the photon counts behind the simulated noise, are
wrong by the ratio of the two. Training warns once when they differ by more than 5 %. Resample the data, or set `model.physics.pixel_spacing` (the detector must then still cover the image),
if the dose has to be right.

## Magnitude networks and phase

A network that gives magnitudes has no phase, but k-space has one. For data consistency and for the scale of `norm: legacy`, the
output gets the phase of the initial image where that explains the measurements better. Aliasing disturbs this phase. With a perfect
network, a smooth phase and a 1D mask, the error left by hard data consistency was 2 % (15 % without the phase). Use
`representation: channels` or `complex` where the phase matters.

## SSIM definitions

Old code used several SSIM definitions (window size, data range, 2D or 3D). A published number is comparable only with the
definition it was computed with. The reproduction table says which was used and keeps rows as "not run" until it is known. The
`evaluate` command uses the maximum of each subject's ground truth as the data range unless `--data-range` is given.

## Weights without metrics

None of the 27 published weights has a published metric on its card. At the time of writing, three reproduction rows have a measured value (ReconResNet,
IXI 3T whole volumes, 100 random local volumes, published weights, noise-free legacy simulation). All three are "not met" at the
pre-set tolerance of 0.005; the paper's test split is not known. See [reproduction](reproduction.md). The other rows are "not run".

## Networks that work in k-space

`ksp-reconresnet`, `centre-ksp-moco` and `moco-reco` run end to end, but after a few minutes of training their results are worse than their
input; nobody has trained them to the end here. The complex variant of `centre-ksp-moco` (NCC1701 model 9) gives NaN with the original's default
arguments. `dualspace-resnet` has a normalisation layer that the original lacks ([why](complex-normalisation.md)).

## Weight licences and training data

The weights carry the licence of their training data, not that of the code: the CHAOS weight must not be used commercially, and the 21
IXI weights are ShareAlike. See [licensing](licensing.md).

## Not done

These are planned or considered, and **not** implemented:

- FIRE adapter (online reconstruction on Siemens scanners).
- 3D Slicer extension.
- Metal artefact simulation for CT.
- Helical CT (only circular fan-beam, parallel-beam and circular cone-beam geometries exist).

Also not done: multi-coil raw data models beyond the smoke-tested recipes; real dynamic or motion-corrupted scanner data in the
tests; any prospective or reader study.

## Photon-counting CT

The `pcct` commands are research tooling for a planned study. No result on real photon-counting data has been produced by this
project yet. Patient data: see [patient-data.md](patient-data.md).
