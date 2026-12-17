# Operators

Research use only. Not a medical device.

An operator is the forward model of a recipe: it turns an image `x` into measurements `y` (k-space, a sinogram, a smaller image) and back. This page lists every registered operator with its parameters and the shape of its measurements, explains the common interface and the scaling conventions, shows how a recipe chooses an operator, and shows how to use one directly in Python. The same operators are used by [`simulate`](simulate.md), by training, and inside unrolled networks.

## A first example

```python
import torch
from patternenhancer.Engineering.physics import build_physics
from patternenhancer.Engineering.simulate.patterns import make_pattern
from patternenhancer.Engineering.datasets import build_dataset

x = build_dataset({"type": "phantom", "size": [64, 64], "length": 1})[0]["x"][None]   # (B, C, H, W)
op = build_physics({"type": "cartesian", "img_size": [64, 64]})
params = make_pattern({"type": "random", "accel": 4}, (64, 64), seed=1)        # unbatched
op.update(**{k: v[None] for k, v in params.items()})                            # batched on dim 0
y = op.A(x)                      # masked k-space, complex
x0 = op.init(y)                  # zero-filled image
print("x", tuple(x.shape), x.dtype, "| y", tuple(y.shape), y.dtype, "| x0", tuple(x0.shape), x0.dtype)
print("sampled part of k-space:", float(op.mask.mean()))
print("relative adjoint error:", op.relative_adjoint_error(x))
print("transform is the full transform:", tuple(op.transform(x).shape), "; backproject(y) == init(y):", torch.allclose(op.backproject(y), x0))
```

Output:

```text
x (1, 1, 64, 64) torch.float32 | y (1, 1, 64, 64) torch.complex64 | x0 (1, 1, 64, 64) torch.complex64
sampled part of k-space: 0.25
relative adjoint error: 3.612425985011214e-07
transform is the full transform: (1, 1, 64, 64) ; backproject(y) == init(y): True
```

## The common interface

All operators derive from `Operator`, which is a DeepInverse `LinearPhysics`. Images are batches `(B, C, *spatial)`. Complex images and complex k-space are native `torch.cfloat`.

| Member | Meaning |
| --- | --- |
| `A(x)` | Forward model: image to measurements. Includes the sampling mask, trajectory or views that are set at that moment. |
| `A_adjoint(y)` | Adjoint of `A`, exact for all operators except `ct-cone` (see below). It is also the gradient of `A`. |
| `transform(x)` | The forward step inside unrolled networks. For Fourier operators it returns the full transform, without the mask. For the others it is `A`. |
| `backproject(y)` | The backward step inside unrolled networks: inverse FFT for Cartesian operators, density-compensated adjoint for non-uniform FFT, Hann-filtered back-projection for parallel and fan beam, FDK for cone beam, a normalised adjoint for super-resolution. |
| `init(y)` | Cheap initial image `x0` from the measurements: zero-filled inverse FFT, density-compensated adjoint, filtered back-projection or interpolation. This is what image-domain networks receive as input. |
| `A_dagger(y)` | Pseudo-inverse. For `cartesian`, `cartesian3d` it is the zero-filled image. For CT it is `backproject`. For the other operators it is the generic DeepInverse method; for `multicoil` the zero-filled image is not the pseudo-inverse. It returned an image of the right shape for `multicoil`, `sr-kspace`, `ct-parallel` and `cartesian`. |
| `update(**params)` | Sets the per-sample parameters named in `batch_params` (mask, trajectory, angles, coil maps), batched on dimension 0. An unknown name raises `KeyError`. |
| `refine(factor)` | The same measurements from an image grid `factor` times finer. [`simulate`](simulate.md) uses it to avoid the inverse crime. |
| `encode(image)` | Measurements from a low-resolution image read from disk. Only `sr-ct-fourier` differs from the identity. |
| `relative_adjoint_error(x)` | `abs(<Ax, u> - <x, A*u>) / abs(<Ax, u>)` for random `u`. `x` only gives shape, dtype and device. |
| `as_deepinv()` | The same operator on real tensors (complex becomes two channels) for DeepInverse models. |
| `complex_image` | `True` if the operator needs and keeps complex images. |

Per-sample parameters (`batch_params`) are buffers. A pattern from `patternenhancer.Engineering.simulate.patterns.make_pattern` gives them without a batch axis; stack them on dimension 0 before `update`, as in the example above. The simulator does this for you.

## Conventions

- **Axis order.** Spatial axes are `(H, W)` in 2D and `(D, H, W)` in 3D, the order of [the readers](data-formats.md). Fourier operators transform the last two (or three) axes.
- **FFT scale.** The FFT is centred and orthonormal (`fftc`, `ifftc`): the zero frequency sits at index `N // 2`, and `norm="ortho"` makes the transform unitary. A trajectory on the Cartesian grid gives exactly `fftc(x)`.
- **Non-uniform FFT.** A trajectory `om` is `(B, 2, samples)` in radians per pixel, in `[-pi, pi]`, rows in image axis order `(H, W)`. K-space has the scale of the orthonormal FFT.
- **CT units.** CT operators work in attenuation `mu` in 1/mm and produce dimensionless line integrals. HU values are converted with `mu = HU * 0.02 / 1000 + 0.02` (`physics.ct.hu2mu`, inverse `mu2hu`). Lengths (`pixel_spacing`, `detector_spacing`, distances) are in mm. `simulate` makes this conversion for projection operators and leaves HU alone for image-space operators.
- **Super-resolution rows sum to one.** Every super-resolution operator is a small dense matrix per axis, and its adjoint is the exact transpose of that matrix. Each row sums to 1, so a constant image, such as a HU offset, keeps its value.
- **MRI intensity.** `simulate` scales MRI volumes to a maximum of 1 before measuring. Noise is `snr_db` below the RMS of the true image, see [simulate](simulate.md#noise).
- **Finer grids.** Constructors that take `fine` build the operator for an image grid `fine` times finer than the measurement grid, with the same field of view. Voxel `i` of the finer grid is at `(i + 0.5) / fine - 0.5` in coarse voxels.

## Operators at a glance

`H`, `W`, `D` are image sizes, `K` is the number of coils, `S` the number of samples on a trajectory, `V` the number of views.

| `type` | Image `x` | Measurements `y` | Per-sample parameters | Typical pattern |
| --- | --- | --- | --- | --- |
| `cartesian` | `(B, 1, H, W)` real or complex | `(B, 1, H, W)` complex | `mask` | `varden1d`, `random`, `poisson`, ... |
| `cartesian3d` | `(B, 1, D, H, W)` | `(B, 1, D, H, W)` complex | `mask` | the mask patterns |
| `multicoil` | `(B, 1, *spatial)` | `(B, K, *spatial)` complex | `mask`, `coil_maps` | the mask patterns |
| `nufft` | `(B, 1, H, W)` | `(B, 1 or K, S)` complex | `om`, `coil_maps` | `golden-angle`, `equidistant`, `spiral`, `fixture` |
| `stack-of-stars` | `(B, 1, D, H, W)` | `(B, 1, D, S)` complex | `om`, `mask` | `golden-angle`, `equidistant` |
| `radial-sinogram` | `(B, 1, H, W)` real | `(B, 1, detectors, spokes)` real | `angles` | built in (no pattern) |
| `ct-parallel` | `(B, C, H, W)` in 1/mm | `(B, C, detectors, V)` | `angles` | `full`, `sparse-view`, `limited-angle`, `limited-view` |
| `ct-fan` | `(B, C, H, W)` in 1/mm | `(B, C, detectors, V)` | `angles` | the same four |
| `ct-cone` | `(B, C, D, H, W)` in 1/mm | `(B, C, rows, V, columns)` | `angles` | the same four |
| `sr-kspace` | `(B, C, *spatial)` | smaller image, real for real `x` | none | none |
| `sr-image` | `(B, C, *spatial)` | smaller image | none | none |
| `sr-ct` | `(B, C, *spatial)` in HU | thicker and blurrier image | none | none |
| `sr-ct-fourier` | `(B, C, *spatial)` real | `(B, C, *padded)` complex | none | none |
| `identity` | any | same as `x` | none | none |
| `one-of` | as its operators | as its operators | `which` | `which` |

The table below comes from a run on phantoms (random images; CPU, except the cone row on a GPU). It confirms the shapes above and shows what the defaults give.

| Operator and arguments | `x` | `y` | `init(y)` | Adjoint error |
| --- | --- | --- | --- | --- |
| `cartesian`, 32 by 32, `varden1d` 0.3 | `(2, 1, 32, 32)` | `(2, 1, 32, 32)` complex | complex | 8e-08 |
| `cartesian3d`, `[8, 16, 16]`, `random` accel 4 | `(2, 1, 8, 16, 16)` | `(2, 1, 8, 16, 16)` complex | complex | 2e-07 |
| `multicoil`, `coil_maps: 6` | `(2, 1, 32, 32)` | `(2, 6, 32, 32)` complex | `(2, 1, 32, 32)` complex | 6e-07 |
| `nufft`, 12 `golden-angle` spokes | `(2, 1, 32, 32)` | `(2, 1, 768)` complex | `(2, 1, 32, 32)` complex | 2e-07 |
| `nufft`, `spiral` 8 arms, 4 turns | `(2, 1, 32, 32)` | `(2, 1, 3224)` complex | `(2, 1, 32, 32)` complex | 3e-07 |
| `stack-of-stars`, `[6, 32, 32]`, 12 spokes | `(1, 1, 6, 32, 32)` | `(1, 1, 6, 768)` complex | `(1, 1, 6, 32, 32)` complex | 2e-07 |
| `radial-sinogram`, defaults | `(2, 1, 32, 32)` | `(2, 1, 46, 64)` real | `(2, 1, 32, 32)` real | 5e-08 |
| `ct-parallel`, 46 detectors, 30 views | `(2, 1, 32, 32)` | `(2, 1, 46, 30)` real | `(2, 1, 32, 32)` real | 2e-07 |
| `ct-fan`, 48 detectors, 36 views | `(2, 1, 32, 32)` | `(2, 1, 48, 36)` real | `(2, 1, 32, 32)` real | 2e-07 |
| `ct-cone`, 16 cubed, 24 by 24 detector, 24 views (GPU) | `(1, 1, 16, 16, 16)` | `(1, 1, 24, 24, 24)` real | `(1, 1, 16, 16, 16)` | 1.5 (white noise) |
| `sr-kspace`, `factor: 2` | `(2, 1, 32, 32)` | `(2, 1, 16, 16)` real | `(2, 1, 32, 32)` real | 3e-07 |
| `sr-kspace`, `[8, 16, 16]`, `factor: 2` | `(1, 1, 8, 16, 16)` | `(1, 1, 4, 8, 8)` real | `(1, 1, 8, 16, 16)` | 5e-07 |
| `sr-image`, `factor: 2` | `(2, 1, 32, 32)` | `(2, 1, 16, 16)` real | `(2, 1, 32, 32)` | 2e-07 |
| `sr-ct`, `[8, 32, 32]`, `slice_fwhm: 3`, blur 1 mm, `factor: 2` | `(1, 1, 8, 32, 32)` | `(1, 1, 2, 16, 16)` real | `(1, 1, 8, 32, 32)` | 1e-07 |
| `sr-ct-fourier`, the same, `pad` 8 | `(1, 1, 8, 32, 32)` | `(1, 1, 24, 32, 32)` complex | `(1, 1, 8, 32, 32)` real | 7e-07 |
| `identity` | `(2, 1, 32, 32)` | `(2, 1, 32, 32)` | same | 0 |
| `one-of`, `sr-kspace` factor 2 or 4 | `(2, 1, 32, 32)` | `(2, 1, 16, 16)` or `(2, 1, 8, 8)` | that of the chosen one | |

The adjoint error is `relative_adjoint_error` on random data (float32). `sr-ct` picked 2 slices from 8 voxels of 1 mm because the slice width of 3 mm gives a step of 3 voxels (`floor(8 / 3)`).

### Cartesian MRI

`cartesian` computes `y = mask * F x` with the centred orthonormal FFT over the last two axes. It accepts real or complex `x`. `cartesian3d` is the same over the last three axes.

| Argument | Default | Meaning |
| --- | --- | --- |
| `img_size` | required | Image size, `[H, W]` or `[D, H, W]`. |
| `mask` | all ones | Sampling mask, broadcast to `(B, 1, *img_size)`. Normally set per sample by `update`. |
| `fine` | `1.0` | Image grid is `fine` times finer than k-space. Used by `refine`. |

`init` is the zero-filled inverse FFT (complex). `A_dagger` gives the same image. `backproject` is the inverse FFT of the unmasked input. 
### Multi-coil MRI and coil maps

`multicoil` computes `y = mask * F (coil_maps * x)`. The image has one channel, the measurements have one channel per coil. It works in 2D or 3D, chosen by `img_size`. `init` and `backproject` are the coil-combined inverse FFT, `sum_c conj(S_c) F^-1 y_c`.

| Argument | Default | Meaning |
| --- | --- | --- |
| `img_size` | required | `[H, W]` or `[D, H, W]`. |
| `mask` | all ones | As for `cartesian`. |
| `coil_maps` | none | Complex maps `(coils, *img_size)` or `(B, coils, *img_size)`, or an integer: that many simulated coils. |
| `fine` | `1.0` | As above. |

The maps must have root-sum-of-squares 1 inside the object. Without maps, `A` raises `ValueError: multicoil has no coil_maps`. The operator refuses an image with a time axis (`multicoil takes (B, 1, ...) images`).

**Simulated maps.** `multicoil.simulate_coil_maps(img_size, coils=8, seed=None, radius=1.5)` makes birdcage-style maps with root-sum-of-squares 1. Without a seed the coils are evenly spaced. With a seed the array is turned and each coil is moved a little. In a recipe, `model.coils: {coils: 8, radius: 1.5}` makes new maps for every sample, see [simulate](simulate.md#coils).

**ESPIRiT maps.** `multicoil.espirit(y, calib=24, kernel=6, threshold=0.02, crop=0.9)` estimates one set of maps from k-space `y` of shape `(B, coils, *spatial)` that has a fully sampled centre of `calib` samples per axis (Uecker et al., 2014). The result is `(B, coils, *spatial)`; the phase is relative to the first coil, and the maps are zero where the largest eigenvalue is below `crop`, that is, where there is no signal. It needs `kernel <= calib <= image size`. The `fastmri` dataset calls it for multi-coil files, with the largest fully sampled centre up to 24 samples, and needs at least 8. The source comments give about 3 s (8 coils) to 10 s (15 coils) per 320 by 320 slice on a CPU (not measured here); the maps are not stored on disk, and the data set keeps the maps of the last `cached_maps` slices in memory.

```python
from patternenhancer.Engineering.datasets import build_dataset
from patternenhancer.Engineering.physics import build_physics
from patternenhancer.Engineering.physics.multicoil import simulate_coil_maps, espirit

x = build_dataset({"type": "phantom", "size": [48, 48], "length": 1})[0]["x"][None]    # (1, 1, 48, 48)
maps = simulate_coil_maps((48, 48), coils=6, seed=3)            # (6, 48, 48)
op = build_physics({"type": "multicoil", "img_size": [48, 48], "coil_maps": maps[None]})
y = op.A(x)                                                     # fully sampled, (1, 6, 48, 48)
estimated = espirit(y, calib=24, kernel=6)                      # (1, 6, 48, 48)
print("estimated maps", tuple(estimated.shape))
inside = estimated.abs().square().sum(1).sqrt()[0][x[0, 0] > 0.1]
print("root-sum-of-squares inside the object:", float(inside.mean()))
combined = build_physics({"type": "multicoil", "img_size": [48, 48], "coil_maps": estimated}).A_adjoint(y)
print("relative error of the combined image:", float((combined.abs() - x).norm() / x.norm()))
```

```text
estimated maps (1, 6, 48, 48)
root-sum-of-squares inside the object: 1.0
relative error of the combined image: 1.9386770873097703e-05
```

The relative error is for a phantom without noise.



### Non-uniform MRI: radial, spiral, stack-of-stars

`nufft` uses `torchkbnufft`. The trajectory comes from the pattern, so one operator serves radial, spiral and any 2D trajectory.

| Argument | Default | Meaning |
| --- | --- | --- |
| `img_size` | required | `[H, W]`. |
| `om` | fully sampled radial | Trajectory `(B, 2, S)` in radians per pixel. The default is `2N` equidistant spokes for `N = max(H, W)`. |
| `coil_maps` | none | Optional maps. With maps `y` has one channel per coil and `A_adjoint` combines the coils. |
| `fine` | `1.0` | As above. |
| `legacy_dcf` | `False` | `True`: the plain ramp of the original MRUnder code, which the published radial weights were trained with. `"shifted"`: the ramp one sample off centre. For reproduction only. |

`backproject` and `init` weight the samples with a density compensation and then apply the adjoint. For radial trajectories the weight is the ramp times the angular width of each spoke (so golden-angle spokes are handled). For other trajectories (spiral) the weight is an iterative estimate scaled on a smooth blob, which can take seconds for a large trajectory; it is cached while the trajectory does not change. The scale is chosen so that `backproject(A(x))` is about `x`. `fully_sampled()` returns the same operator with as many spokes as samples per spoke (radial trajectories only).

`stack-of-stars` is radial in plane and Cartesian along the first axis. `x` is `(B, 1, D, H, W)`, `y` is `(B, 1, D, S)`, and `mask` `(B, 1, D, 1)` selects the measured partitions. It has the arguments `img_size`, `om`, `mask`, `fine`, `legacy_dcf`; there are no coil maps.

`radial-sinogram` turns radial k-space into a sinogram through the projection-slice theorem, for the PD-UNet MRI setting. A magnitude image `(B, 1, H, W)` becomes the sinogram of its radial k-space `(B, 1, detectors, spokes)`. It builds on `ct-parallel`, so it accepts the arguments of that operator, with these differences:

| Argument | Default | Meaning |
| --- | --- | --- |
| `spokes` | `2 * max(H, W)` | Number of spokes. |
| `kind` | `equidistant` | `equidistant` or `golden-angle`. |
| `angles` | from `spokes` and `kind` | View angles in degrees, instead of `spokes`. |
| `n_detectors` | `ceil(sqrt(2) * N * pixel_spacing)` | 512 spokes and 363 detectors for `N = 256`. |

The module also has `kspace_to_sinogram(k, om, img_size, n_detectors)` and its inverse `sinogram_to_kspace`.

### CT: parallel, fan and cone beam

All CT operators share the geometry conventions: the view angle is in degrees, `x` runs to the right (columns), `y` down (rows), the origin is the image centre. Rays run along `(sin a, cos a)`. For parallel and fan beam, `A` is Joseph's method with a ray-driven projector written for this package; cone beam uses ASTRA. `backproject` is the Hann-filtered back-projection (parallel, fan) or FDK (cone), and `init` and `A_dagger` use it.

| Argument | Default | Meaning |
| --- | --- | --- |
| `geometry` | none | Name of a file in `Cargo/geometries` (`pd-unet-parallel`, `pd-unet-fan`, `pd-unet-cone`). Any other argument you give wins over the file. |
| `img_size` | required (or in the file) | `[H, W]`, cone: `[D, H, W]`. |
| `n_detectors` | required | Number of detector pixels. Cone: `[rows, columns]`. |
| `angles` or `n_angles` | one of them is required | View angles in degrees, or the number of views spread evenly over `arc`. |
| `arc` | `180` parallel, `360` fan and cone | Angular range in degrees. |
| `pixel_spacing` | `1.0` | Image pixel size in mm. |
| `detector_spacing` | `1.0` | Detector pixel size in mm (fan and cone: on the detector). Cone accepts one number or a pair `(rows, columns)`. |
| `filter` | `hann` | `hann` or `ramp`, the filter of the back-projection. Anything else raises `ValueError`. |
| `source_distance`, `detector_distance` | required for fan and cone | Source to rotation axis, and rotation axis to detector, in mm. |

`ct-parallel`: `x (B, C, H, W)` gives `y (B, C, detectors, V)`. `ct-fan`: a point source and a flat detector. There are no Parker weights, so `backproject` is only approximate for an arc below 360 degrees. A detector smaller than the field of view (a truncated detector, a smaller `n_detectors`) is allowed.

`ct-cone` is a circular cone-beam geometry with a flat detector: `x (B, C, D, H, W)` gives `y (B, C, rows, V, columns)`. It needs the optional extra `patternenhancer[cone]`, which installs ASTRA (GPL v3), and a CUDA GPU; without ASTRA it raises `ImportError: ct-cone needs astra-toolbox`. It was only tested on a single GPU.

!!! warning
    ASTRA projects along rays and back-projects per voxel, so for `ct-cone` `A_adjoint` is not the exact transpose of `A`. The package measured the relative mismatch of `<Ax, y>` and `<x, A*y>` as 3e-5 for non-negative data, 5e-3 for smooth zero-mean data and 1.5 for white noise, which is what `relative_adjoint_error` uses. Do not run long conjugate-gradient or LSQR iterations with this operator. A run of a 16-cubed volume here gave a relative adjoint error of 1.54 on random data, in line with the last value.

Views are chosen by a pattern: `full`, `sparse-view` (every `every`-th view), `limited-angle` (`degrees` contiguous, from `start`) and `limited-view` (`indices` or a random `count`). `backproject` counts the views as evenly spread over `arc`, whichever were selected. The first dimension of `angles` may be 1 (the same views for the whole batch) or `B`.

```python
from patternenhancer.Engineering.physics import build_physics

fan = build_physics({"type": "ct-fan", "geometry": "pd-unet-fan"})
print(fan.img_size, fan.n_detectors, tuple(fan.angles.shape))
parallel = build_physics({"type": "ct-parallel", "geometry": "pd-unet-parallel", "n_detectors": 46, "n_angles": 30})
print(parallel.n_detectors, tuple(parallel.angles.shape))
```

```text
(256, 256) 511 (1, 360)
46 (1, 30)
```

An explicit argument wins over the file: the second operator has 46 detectors and 30 views, not those of the file.

### Super-resolution degradations

The input `x` is the high-resolution (HR) image and `y = A(x)` the low-resolution (LR) one. Every operator is separable: one dense matrix per spatial axis. `init` interpolates `y` back to the HR grid with `mode`; `backproject` is the adjoint divided by its response to a constant. Voxels that no LR sample sees (dropped slices, gaps between slices) are interpolated.

The interpolation `mode` is one of `sinc`, `linear`, `cubic`, `bilinear`, `trilinear`. The last two are torch's resize; they treat LR samples as centres of equal blocks, which shifts `sr-kspace` and `sr-image` results by `(factor - 1) / 2` voxels, as in the original dynamic MRI code.

| `type` | What it does | Arguments (besides `img_size`, `mode`, `fine`) |
| --- | --- | --- |
| `sr-kspace` | MRI: only the centre of k-space is acquired. Real `x` gives real `y = Re(K x)`; a constant keeps its value. | One of `lr_size` (kept size per truncated axis), `fraction` (part of k-space) or `factor`. `axes`: truncated axes, all by default (use `[-2, -1]` for dynamic MRI). `zeropad` keeps the matrix size. `slice_step`: keep every s-th slice of `(D, H, W)`. `legacy_scale`. Default `mode`: `sinc`. |
| `sr-image` | MRI: linear resampling with a Gaussian anti-alias filter to voxels `factor` times larger. Non-integer factors are allowed. | `factor`: number, or one per axis. Default `mode`: `sinc`. |
| `sr-ct` | CT: thick slices, in-plane blur and coarser sampling, in HU. | `spacing` (required, voxel size in mm per axis), `slice_fwhm`, `slice_profile` (`box`, `gaussian`, `trapezoid`, or `[offsets in mm, sensitivities]`), `slice_increment`, `slice_axis` (default `-3`), `blur`, `factor`. Default `mode`: `linear`. |
| `sr-ct-fourier` | `sr-ct` measured in the Fourier domain, for Fourier primal-dual networks: real HU image `x`, complex `y_F = F P U A x`. | The arguments of `sr-ct` and `pad` (voxels added at each end of the slice axis, or one number per axis; default 8). `mode` is one of `sinc`, `linear`, `cubic`. |

Details of `sr-ct` (lengths in mm):

- `blur` is `{"fwhm": mm}` for a Gaussian, `{"mtf50": f}` or `{"mtf10": f}` for the Gaussian with that frequency in cycles/mm (divide lp/cm by 10), or `{"curve": [frequencies, mtf]}` (zero beyond the last frequency).
- `slice_fwhm` and `slice_increment` default to each other, which gives contiguous slices. `factor` is the in-plane decimation, one number or one per in-plane axis.
- The LR grid is centred in the HR volume and has `floor(extent / step)` samples. Beyond the volume the edge is replicated.
- A 2D axial image has no slice axis: give `slice_axis: -2` or `-1` for coronal or sagittal 2D images, and no slice arguments for axial ones.

Details of `sr-kspace`: `legacy_scale: true` reproduces the old `performUndersampling` followed by `abs()`: the result is `N / M` times too bright when the matrix shrinks and is the magnitude of a complex image, so `A` is not linear. Use it only to reproduce published numbers.

`sr-ct-fourier` is not acquired data: `y_F` is computed on the fly. `encode(y)` turns an LR image read from disk into `y_F`. `lr_affine(affine)` (on all super-resolution operators) gives the affine of the LR grid from that of `x`, in the reader's file order. `pcct calibrate` estimates `slice_fwhm`, `blur` and noise from real pairs, see [pcct](pcct.md).

### Identity and one-of

`identity` is `y = x`, for denoising. It has no `refine`, so `simulate` uses no finer grid.

`one-of` holds several operators of the same image size and picks one for each batch, for cross-scale training where each batch has another super-resolution factor.

```yaml
model:
  physics:
    type: one-of
    operators:
      - {type: sr-image, img_size: [64, 64, 64], factor: 2}
      - {type: sr-image, img_size: [64, 64, 64], factor: 4}
  pattern: {type: which, n: 2}
```

The pattern `which` draws an integer for each sample, and the operator takes the first sample's value for the whole batch, because measurements of different operators differ in size. Operators of different image sizes are refused. It works for image networks only.

## How a recipe chooses an operator

The operator is the `physics` entry of the `model:` section of a [recipe](../recipe-reference.md). It is a mapping with `type` (the name in the first column of the table above) and the arguments of that operator. Its sampling is the `pattern` entry, its measurement noise the `noise` entry.

```yaml
model:
  physics: {type: nufft, img_size: [256, 256]}
  pattern: {type: golden-angle, spokes: 30}
  noise: {type: gaussian, snr_db: 25}
```

- An unknown `type` raises `KeyError: unknown operator '...'; known: ...`.
- A CT operator may name a stored geometry: `{type: ct-fan, geometry: pd-unet-fan}`; explicit arguments override the file.
- `img_size` may be left out when you use `simulate`; each volume then gives its own size. The shipped training recipes spell it out.
- If you change `physics` or `pattern` on the command line of `train`, also describe the new setting with `--recipe`, see [train](train.md).
- The pattern must give the parameters that the operator expects. Mask patterns suit `cartesian`, `cartesian3d`, `multicoil` (and `stack-of-stars`' partition mask); `golden-angle`, `equidistant`, `spiral` and `fixture` with a stored trajectory suit `nufft` and `stack-of-stars`; view patterns suit the CT operators; `which` suits `one-of`. All patterns are in [simulate](simulate.md#sampling-patterns). A mismatch is reported when the first sample is made, as `KeyError: <Operator> has no per-sample parameter [...]`.

## Choosing and trying an operator

| You want to | Use |
| --- | --- |
| Undersampled single-coil Cartesian MRI | `cartesian` and a mask pattern |
| The same with several coils | `multicoil`, with `coils` in the recipe or the maps of your data |
| Radial or spiral MRI | `nufft` and `golden-angle`, `equidistant` or `spiral` |
| 3D radial in plane, Cartesian through plane | `stack-of-stars` |
| A network that works on sinograms of radial MRI | `radial-sinogram` |
| Sparse, limited or truncated CT | `ct-parallel` or `ct-fan` with a view pattern |
| Cone-beam CT, with ASTRA and a GPU | `ct-cone` |
| Lower-resolution MRI | `sr-kspace` or `sr-image` |
| Thicker, blurrier CT | `sr-ct`, or `sr-ct-fourier` for a Fourier dual network |
| Denoising only | `identity` |
| Several resolutions in one training | `one-of` with the pattern `which` |

The tutorials in [tutorials](../tutorials/index.md) show each setting end to end.

## Limits

- `ct-cone` needs ASTRA and CUDA, and its adjoint is approximate (above).
- `ct-fan` and `ct-cone` have no Parker weights: `backproject` of an arc below 360 degrees is approximate.
- Simulation with a finer grid (`fine`) is possible for the operators that have `refine`; `identity` has none.
- `nufft` with a spiral or other non-radial trajectory computes its density compensation iteratively; the source says this can take seconds for a large trajectory.
- `sr-ct` applies a measured radial MTF along each axis, which is exact for Gaussians only.
- The noise of `sr-ct` data is not part of the operator; add it with the `ct-image` noise, see [simulate](simulate.md#noise).
