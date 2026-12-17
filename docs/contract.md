# Developer contract

Read this before adding code. It fixes the interfaces between the folders so that they can be developed separately.

## Ground rules

- Python 3.11+, torch 2.x, Lightning 2.6, deepinv 0.5.0. Import everything through the package: `from patternenhancer.Engineering...`.
  Inside a package use relative imports. Never `import Bridge` (only `src/` is on the path, so it fails).
- The least code that fully works. No wrappers, options or abstractions nobody asked for. Reuse what is here.
- Comments only for the *why*. A shortcut with a known limit is marked `# shortcut: <limit>, <when to upgrade>`.
- Ported files state in the module docstring: original repository and path, original copyright line, what changed.
  Do not copy `__license__ = "GPL"` tags: that code was relicensed to Apache-2.0 by its author for this repository.
  Code from pd-unet and tricorder keeps "MIT, Copyright (c) 2022 phernst" / "MIT, Soumick Chatterjee" in that line.
- Port equivalence is tested against the original code with the `legacy` fixture in `tests/conftest.py` (see
  `tests/test_reconresnet.py`): same state dict, same input, maximum difference below 1e-5.
- Modules register themselves and are found automatically (`utils/discover.py` imports every module of `Engineering/physics`,
  `Engineering/datasets`, `Engineering/datasets/io`, `Engineering/losses` and every package in `Bridge/WarpDrives`). There is
  no shared list to edit.
- Every non-trivial piece has a small test in `tests/test_<topic>.py` (pytest, CPU, under 20 s; otherwise mark `slow` or `gpu`).
- No network access, no telemetry and no absolute paths in library code. Never log patient data.
- Seeds: every random choice takes a `torch.Generator` or an integer seed. No use of the global RNG in simulation.

## Conventions

- Tensors: images `(B, C, H, W)`, `(B, C, D, H, W)` (3D: depth/through-plane first), dynamic `(B, C, T, ...)`.
  Volumes on disk keep their own axis order; readers return `(D, H, W)` plus the affine needed to go back.
- Complex images and k-space are native `torch.cfloat`. K-space of a multi-coil slice is `(B, coils, H, W)`.
- FFT: centred and orthonormal, `Engineering/physics/fft.py` (`fftc`, `ifftc`, `dim=(-2, -1)` by default). No other FFT helper.
- Sinograms: `(B, 1, detectors, angles)`; cone-beam `(B, 1, rows, angles, columns)`. Angles in degrees.
- CT is in HU on disk and in datasets, in attenuation (1/mm) inside CT operators and their models; `hu2mu`/`mu2hu`
  in `Engineering/physics/ct.py`, applied once in the dataset. Image-space CT SR stays in HU.
- Ground truth is never normalised by a statistic of the input. Datasets scale MRI ground truth to [0, 1] by its own volume
  maximum, so losses and metrics have data range 1.
- Legacy masks are `Cargo/masks/*.npz` (`patterns.fixture(name)`): `mask` (bool, centred k-space), or `om`
  (k-space trajectory in [-pi, pi], spoke after spoke) and `dcf`. The golden-angle trajectories are exactly
  `(sin, cos)(i * 111.246117975 deg) * linspace(-pi, pi, 2N)` for spoke i.

## Batch

A dict produced by a dataset, or completed on the device by the simulator:

| key | meaning |
| --- | --- |
| `x` | ground truth, absent at inference |
| `y` | measurements, absent for plain image pairs |
| `x0` | the operator's initial image |
| `lr` | low-resolution image read from disk, instead of `y`: then `y = physics.encode(lr)` |
| `params` | dict of per-sample operator tensors (`mask`, `angles`, `coil_maps`), given to `physics.update(**params)`; next to `x` they replace what the simulator would draw (measured coil maps) |
| `prior` | optional extra image channels (previous time point, other contrast) |
| `meta` | `subject`, `slice`, `affine`, `spacing`, `scanner`, `seed`, `scale`, ... (collatable values only) |

## Models (`Bridge/WarpDrives/<Family>/`)

- Plain `nn.Module`. Image models: `net(x0)`. Models with `needs_physics=True`: `net(x0, y=y, physics=physics)`.
- Output is the image, or `(image, aux)` in training mode, in which case the model also has
  `aux_loss(aux, target, loss_fn) -> tensor`.
- Parameter names of ported models equal the original ones, so that original state dicts load with `strict=True`
  (or with a key map in `Transporter/convert.py` when that is impossible).
- `@register(name, Capability(...), paper=..., model_ids={0: {...}})` from `patternenhancer.Bridge.Registry` on the class.
- The package `__init__.py` imports the modules so that registration runs.

## Operators (`Engineering/physics/`)

Subclass `Operator` (`base.py`; `cartesian.py` is the model to follow) and decorate with `@register_operator(name)`.

| method | meaning |
| --- | --- |
| `A`, `A_adjoint` | the linear operator and its exact adjoint, `relative_adjoint_error(x) < 1e-4` in fp32 (`ct-cone` is exempt: ASTRA's projector pair is not matched, see `cone.py`) |
| `init(y)` | cheap initial image `x0` |
| `transform(x)`, `backproject(y)` | the forward and backward steps inside unrolled networks: full unmasked FFT and inverse FFT for Fourier operators; `A` and Hann-filtered back-projection or FDK for CT |
| `refine(factor)` | operator with the same measurements from a grid `factor` times finer, for simulation |
| `encode(image)` | measurement `y` from a stored low-resolution image (SR operators); the identity by default |
| `update(**params)` | sets the per-sample tensors named in `batch_params`, batched on dim 0 |

Registered names: `cartesian`, `cartesian3d`, `multicoil`, `nufft`, `stack-of-stars`, `radial-sinogram`, `ct-parallel`,
`ct-fan`, `ct-cone`, `sr-kspace`, `sr-image`, `sr-ct`,
`sr-ct-fourier`, `identity`, `one-of`.

## Simulation (`Engineering/simulate/`)

`Simulator(physics, pattern, noise, fine=2.0, legacy=False, phase=None, coils=None)`; `simulator(x, seeds, given=params) -> {"x", "y", "x0", "params"}` on any
device. `simulator.physics` is the model's operator. Patterns: `@register_pattern(name)` functions
`(shape, generator, **args) -> {param: tensor}` in `patterns.py`. Noise: functions in the `NOISE` table of `noise.py`.
`snr_db` (type `gaussian`) sets the noise of every sample to `10^(-snr_db/20)` times the RMS of the ground-truth image of that sample,
the same for every operator, pattern and trajectory: it is the noise per pixel of the fully sampled image.
`fine` acts on CT and image-space SR. Fourier operators, `sr-kspace` and `identity` ignore it: a band-limited image on a
finer grid has the same k-space, so there the protection against the inverse crime is the noise; recipes must set it.
A truncated detector (setting pattern `truncated`) is not a pattern here: give the CT operator a smaller `n_detectors`.
`legacy=True`: same operator, no noise (the inverse crime), used only to reproduce papers.

## Normalisation (`Engineering/datasets/norm.py`)

See the docstring of `Normaliser`. `input` (default) scales the network's inputs by the peak of `x0` and multiplies the
output back; the truth is untouched. `legacy` is NCC1701's `divbymaxvol` and is what the published weights need. A dataset that has
divided a volume by its maximum puts that factor in `meta["x_max"]`, and then the normaliser does not divide again.

## Engine

`Bridge/AuxiliaryEngines/ReconEngine.py` is the only LightningModule. Recipes are LightningCLI YAML files in
`executors/<Task>/recipes/` with a `recipe:` head `{status, setting, paper, notes, base}`; see `reconresnet-2d-varden1d30.yaml`.
Weights are folders with `model.safetensors`, `config.json` (arguments of `ReconEngine`) and a `README.md` whose front
matter is the weight card.

## CLI (`Bridge/cli.py`)

`@command(name, help)` registers `function(args)`; `function.arguments(parser)` adds its options. Heavy imports go inside the
function, so that `patternenhancer --help` stays fast.
