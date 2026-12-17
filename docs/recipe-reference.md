# Recipe reference

A recipe is one YAML file in `executors/<Task>/recipes/`. It is a complete LightningCLI configuration for one setting, plus a
`recipe:` head. `patternenhancer train --config <name or file>` runs it. The list of all recipes, generated from the registry, is in
[recipe list](recipes.md).

## Status

| Status | Meaning | Supported |
| --- | --- | --- |
| `tested` | The test suite trains it for a few steps on a phantom with shrunk sizes, and the loss falls. It also builds at full size | yes |
| `reproduces-paper` | Written to reproduce a published result, with the original (often noise-free, inverse-crime) simulation. Its note says "not run to the end yet" until the number is reproduced | no |
| `experimental` | Anything else, for example zero-shot models | no |

"Supported" means `tested`. The [support matrix](support-matrix.md) lists the settings that have a tested recipe.

## Sections

```yaml
recipe:                # the head: read by the registry, not by Lightning
  status: tested
  paper: 10.1016/j.compbiomed.2022.105321   # optional DOI
  setting: {modality: mri, task: recon, dim: 2d, sampling: cartesian, pattern: varden1d, domain: image,
            dtype: real, coils: single, params: {fraction: 0.3}}
  notes: free text
model:                 # arguments of ReconEngine
  arch: reconresnet
  arch_args: {}        # constructor arguments of the architecture
  physics: {type: cartesian, img_size: [256, 256]}
  pattern: {type: varden1d, fraction: 0.3}
  noise: {type: gaussian, snr_db: 25}
  fine: 2.0            # simulate from a grid this many times finer (CT and image-space super-resolution)
  legacy: false        # true: same operator, no noise (the inverse crime); reproduction only
  loss: l1
  lr: 1.0e-4
  optimiser: Adam
  optimiser_args: {}
  scheduler: {type: StepLR, step_size: 50, gamma: 0.1}
  norm: input          # input | legacy | window | none
  dc: soft             # data consistency after the network: soft | hard (hard puts the noise of the measurements back)
  representation: magnitude   # magnitude | channels | complex
  phase: {}            # give magnitude data a synthetic smooth phase
  coils: {coils: 8}    # simulated coil maps, unless the data bring their own (fastmri)
  self_supervised: {type: auto}  # no ground truth: ssdu | noise2inverse | auto (what fits the operator)
  init: xavier
data:                  # arguments of ReconData
  train: {type: slices, root: DATA/MRI/train, crop: 256}
  val: {type: slices, root: DATA/MRI/val, crop: 256}
  batch_size: 4
trainer: {max_epochs: 100, precision: 16-mixed, accelerator: auto, devices: 1}
```

`recipe.setting` is copied to the weight card. The head has the keys `status`, `setting`, `paper` and `notes`. The `pcct-*` recipes
add `base`, the recipe whose data, window, loss and budget they share (they change the model only). Inside `model` and `data` only the keys above exist: LightningCLI rejects unknown ones.

## Registered names

| Section | Names (from the registry at the time of writing) |
| --- | --- |
| `model.arch` | The architectures in the [support matrix](support-matrix.md) |
| `model.physics.type` | `cartesian`, `cartesian3d`, `multicoil`, `nufft`, `stack-of-stars`, `radial-sinogram`, `ct-parallel`, `ct-fan`, `ct-cone`, `sr-kspace`, `sr-image`, `sr-ct`, `sr-ct-fourier`, `identity`, `one-of` |
| `model.pattern.type` | `varden1d`, `varden2d`, `varden2d-v0`, `uniform`, `equispaced`, `centre`, `highfreq`, `random`, `poisson`, `golden-angle`, `equidistant`, `spiral`, `sparse-view`, `limited-angle`, `limited-view`, `full`, `dynamic`, `fixture` (a stored legacy mask by `name`), `choice`, `which` |
| `model.noise.type` | `gaussian` (`snr_db`: noise per sample relative to the RMS of the true image, for any trajectory; or `sigma`), `ct` (`I0`, `sigma_e`), `ct-image` |
| `model.loss` | `l1`, `mse`, `ssim`, `ssim3d-legacy`, `msssim`, `rmse`, `restoration`, `complex-l1`, `magnitude-phase`, `mixed-gradient`, `perceptual` |
| `data.*.type` | `phantom`, `slices`, `patches`, `pairs`, `dynamic`, `fastmri`, `measurements` |

Options that `slices`, `patches` and `pairs` share: `split_csv` and `split`; `units` (`max`, `hu` or `mu`); `prior_root`, a folder with
a second contrast of the same subjects (same file names, same grid), which the network gets as an extra input channel and `infer` as
`--prior`; and `augment: true`, random flips along all axes and quarter turns of square 2D images. Leave `augment` out of `val`.
Training with a CT operator warns when the pixels of the images differ by more than 5 % from `model.physics.pixel_spacing`.

`model.physics` may name a stored geometry instead of spelling it out: `{type: ct-fan, geometry: pd-unet-fan}` reads
`Cargo/geometries/pd-unet-fan.yaml`. Stored masks and trajectories are in `Cargo/masks/*.npz`.

## Useful commands

```bash
patternenhancer train --config reconresnet-2d-varden1d30 --output w --print_config   # the fully resolved config
patternenhancer train --config my-recipe.yaml --output w --trainer.max_epochs=5       # any LightningCLI option
patternenhancer list --modality ct --sampling fan                                     # recipes for a setting
```

If you override `--model.physics` or `--model.pattern` on the command line, give `--recipe='{"setting": {...}}'` as well. `train`
refuses otherwise: the card would describe a setting that was not trained. A recipe file that carries its own `recipe:` head, like the files in `docs/examples/`, needs no such option. Note that the
card then names the head's setting even if you shrank the sizes: the shrunk examples write cards that describe the full-size
setting, so treat their weights as throw-away.

The shrunk recipes in `docs/examples/` are the tested recipes with sizes made small enough to run in seconds. They are used by
the [tutorials](tutorials/index.md).
