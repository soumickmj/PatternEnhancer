# Models

This page describes every architecture in the registry: what problem it solves, what goes in and out, which arguments you can set in a
recipe (`model.arch_args`), which recipes and weights exist, and where it breaks. There are 27 architectures. Start with the table
below, then read the section of the family you picked.

```bash
patternenhancer list --modality mri --task recon --dim 2d --sampling cartesian --pattern varden1d   # what exists for a setting
```

```python
from patternenhancer.Bridge.Registry import architectures, build_model

print(len(architectures()))                                      # 27
net = build_model("reconresnet", res_blocks=1, starting_nfeatures=4)   # any arch_args as keywords
```

The list is read from the code (`patternenhancer.Bridge.Registry.architectures()`), so it cannot be older than the code. The
generated [support matrix](../support-matrix.md) shows the same list as a table of what each architecture accepts. Recipe status in this
page: "tested" means that the recipe trains for a few steps on a phantom in the test suite and its loss falls. It does not mean that
the network was trained to convergence on real data. "Reproduces-paper" means that the recipe holds the settings of a paper. The notes of
these recipes say that they have not been run to the end yet.

!!! warning
    PatternEnhancer is research software, not a medical device. Nothing on this page is a statement about clinical quality.

## Which model should I use?

| You have | Start with | Why | Weights | Read |
| --- | --- | --- | --- | --- |
| 2D undersampled MRI, Cartesian or radial, single or multi coil | `reconresnet` | the only architecture with published weights for this task, and tested recipes for Cartesian, radial, spiral and multi-coil data | 26 | [ReconResNet](#reconresnet) |
| 3D undersampled MRI (Cartesian Poisson, stack of stars) | `reconresnet` with `is3D: true` | tested 3D recipes | none | [ReconResNet](#reconresnet) |
| Complex-valued MRI (phase matters, for example thermometry) | `fourier-pdnet` or `fourier-pdunet` with `complex_primal: true` | complex layers, data consistency through the Fourier transform | none | [Fourier PD](#fourier-pdnet) |
| Sparse-view, limited-angle or truncated CT, fan or parallel beam | `pd-unet` | tested recipes for each geometry | none | [PD-UNet](#pd-unet) |
| Sparse-view cone-beam CT | `pd-unet` with `dim: 3` | tested recipe, needs ASTRA and a GPU | none | [PD-UNet](#pd-unet) |
| Noisy images (MRI magnitude, low-dose CT) | `reconresnet` | tested denoising recipes | none | [ReconResNet](#reconresnet) |
| 3D MRI super-resolution, k-space truncation or resampling | `unet3d` | tested recipes, one published weight | 1 | [UNet](#unet3d) |
| Dynamic 3D MRI super-resolution with a static prior scan | `ddos-unet` | takes the previous time point as a second channel | none | [DDoS-UNet](#ddos-unet) |
| Thick-slice CT (photon-counting CT) | see the [PCCT page](pcct.md); `unet3d`, `pd-unet`, `shuffleunet`, `rrdb` and others have tested recipes | one recipe per architecture on the same data | none | [Super-resolution](#super-resolution-networks) |
| A baseline that needs no training | `interpolation` | resamples at the true sample positions: the floor a trained model must beat | none | [Interpolation](#interpolation) |
| A prior from outside, no training data | `drunet-pnp` or `ram` | pretrained denoiser or generalist network, run zero-shot (experimental) | third-party | [DeepInverse](#deepinverse-and-plug-and-play) |
| Rigid in-plane motion in Cartesian MRI | `centre-ksp-moco` or `moco-reco` | the original motion-correction networks | none | [Motion correction](#motion-correction) |
| An architecture to compare with | `shuffleunet`, `unet-mss`, `rrdb`, `spsr` | the models of the Beyond Nyquist and ShuffleUNet papers | none | [Super-resolution](#super-resolution-networks) |

Weights are listed in the [model zoo](../model-zoo.md). The 27 weights belong to `reconresnet` (26) and `unet3d` (1). Every other
architecture has to be trained with a [recipe](../recipes.md).

## How a model is called

Every architecture is a plain `torch.nn.Module` that the training engine wraps.

- Image models: `net(x0)`, where `x0` is the operator's first image estimate.
- Models that need physics (`Needs physics: yes`): `net(x0, y=y, physics=physics)`. `y` are the measurements and `physics` is the
  operator of the recipe.
- A second input (another contrast, the previous time point) is a batch key `prior`. The engine concatenates it to `x0` along the
  channel axis, so the network needs `in_channels` one larger. Only `ddos-unet` is built for it.
- In training mode some networks return `(image, aux)` and have `aux_loss(aux, target, loss_fn)`: `unet-mss`, `unet-vseg`, `srcnn3d`,
  `thisnewnet`, `spsr`, `centre-ksp-moco` and `moco-reco`. In evaluation mode they return the image only.
- Shapes are `(B, C, H, W)` in 2D and `(B, C, D, H, W)` in 3D, depth first. See the [developer contract](../contract.md).

## ReconResNet family

### reconresnet

**Problem.** Removes undersampling artefacts, noise or blur from an image. It works on the image that the operator makes from the
measurements (zero-filled inverse FFT, density-compensated adjoint, filtered back-projection), so it does not need to know the
operator.

**Idea.** A residual network with an encoder of `updown_blocks` stride-2 convolutions, `res_blocks` residual blocks at the lowest
resolution and a decoder that returns to the input size. Instance normalisation, PReLU and dropout sit inside the blocks. `forwardV`
adds skip connections from the input.

| | |
| --- | --- |
| Input | `(B, in_channels, H, W)`, or `(B, in_channels, D, H, W)` with `is3D: true`; real image |
| Output | `(B, out_channels, ...)`, same size. With the default `convtrans` up-sampling, a size that is not divisible by `2**updown_blocks` comes back larger (30 gives 32); the engine crops the output |
| Physics, prior | no, no |
| Declared | any modality; recon, sr, denoise, moco; 2D and 3D; any sampling; image domain; real; single or multi coil; memory medium |
| Recipes | tested: `reconresnet-2d-varden1d30`, `reconresnet-2d-radial`, `reconresnet-2d-spiral`, `reconresnet-2d-cartesian-multicoil`, `reconresnet-2d-fastmri-multicoil`, `reconresnet-2d-mri-denoise`, `reconresnet-3d-cartesian-poisson`, `reconresnet-3d-stack-of-stars`, `reconresnet-ct-parallel-lowdose`, `reconresnet-ct-mtf-blur`, `pcct-reconresnet`; reproduces-paper: `reconresnet-paper-varden1d`, `reconresnet-paper-radial`, `reconresnet-paper-uniform` |
| Weights | 26: 2D, real, IXI T1 or DS6 MRA; 19 Cartesian and 7 radial (see the [model zoo](../model-zoo.md)) |
| Paper | ReconResNet: Regularised residual learning for MR image reconstruction of Undersampled Cartesian and Radial data, Computers in Biology and Medicine 2022, DOI 10.1016/j.compbiomed.2022.105321 |
| Limits | The default head is a sigmoid: the output is in [0, 1], so the data must be scaled (`norm: legacy` or `input`). For HU or attenuation use `out_act: null` (and usually `forwardV: 1`). |

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `in_channels` | 1 | Input channels. Add one for each `prior` channel |
| `out_channels` | 1 | Output channels |
| `res_blocks` | 14 | Residual blocks at the lowest resolution |
| `starting_nfeatures` | 64 | Filters of the first convolution; doubles at each down-sampling |
| `updown_blocks` | 2 | Number of stride-2 down-sampling blocks, and the same number of up-sampling blocks |
| `is_relu_leaky` | `true` | PReLU (`true`) or ReLU (`false`) |
| `do_batchnorm` | `false` | Batch normalisation instead of instance normalisation |
| `res_drop_prob` | 0.2 | Dropout probability in the residual blocks (also what `mc-dropout` [uncertainty](uncertainty.md) switches on) |
| `is_replicatepad` | 0 | Replication padding if true, reflection padding if 0 |
| `out_act` | `sigmoid` | `sigmoid`, `tanh`, `relu` (PReLU when `is_relu_leaky`), or `null` for a linear output |
| `forwardV` | 0 | 0: the paper. 1: the output is the input plus the network. 2: also a skip over the residual blocks. 3: also adds the input to the first features. 4: also adds the first features to the last. 5: instead of 4, a skip at every up-sampling level |
| `upinterp_algo` | `convtrans` | `convtrans` (transposed convolution), or an interpolation mode: `bilinear`, `trilinear`, `nearest`, `sinc` and so on, followed by a convolution. Interpolation modes give back exactly the size of the skip, so any image size works |
| `post_interp_convtrans` | `false` | With `convtrans`: resize to the skip's size if it differs, then a 1x1 convolution |
| `is3D` | `false` | 3D layers |

```yaml
model:
  arch: reconresnet
  arch_args: {is3D: true, starting_nfeatures: 32}
```

### reconresnet-slicewise

**Problem.** Through-plane super-resolution of a 3D volume with a 2D network, at lower cost than a 3D network.

**Idea.** The 2D `reconresnet`, applied to every slice of the plane `plane` of a 3D patch. The patch goes in and out as a volume, so
the comparison with 3D models is on the same data. Layers and parameter names equal those of the 2D `reconresnet`, so its 2D weights load.

| | |
| --- | --- |
| Input, output | `(B, C, D, H, W)` in and out, same size |
| Physics, prior | no, no |
| Declared | sr, denoise; 3D; any sampling; real; memory low |
| Recipes | tested: `pcct-reconresnet-slicewise` |
| Weights | none |
| Paper | as `reconresnet` |
| Limits | the slices are 2D images: there is no context across the slice axis in the network |

Arguments: `plane` (default -2: the axis across the slices; -2 is coronal slices, -1 sagittal slices) and all arguments of
[`reconresnet`](#reconresnet). Use `is3D: false` (the default).

### dualspace-resnet

**Problem.** Cartesian MRI reconstruction with a network in k-space and a network in the image, joined.

**Idea.** A complex-valued ReconResNet in k-space and a real ReconResNet in the image domain. `connect_mode` says how they join:
`serial` (k-space network first, then the image network), `parallel` (the mean of both in k-space) or `w_parallel` (the same with a
learned weight). Real image in, real image out. The complex layers are normalised with `complex_norm: rms` by default. This differs from
the original code, which had no normalisation and gave NaN within 18 to 58 steps in a test; see [complex normalisation](../complex-normalisation.md).

| | |
| --- | --- |
| Input, output | `(B, 1, H, W)` in and out; the FFT is in-plane also with `is3D` |
| Physics, prior | no, no |
| Declared | MRI; recon; 2D and 3D; Cartesian; dual domain; real; single or multi coil; memory medium |
| Recipes | experimental: `dualspace-resnet-paper` (`connect_mode: serial`, `post_interp_convtrans: true`) |
| Weights | none; no publication or weight is known |
| Paper | none in the registry |
| Limits | The parallel modes need `in_channels == out_channels`. Inputs are normalised per sample unless `legacy_norm` is true |

It takes the arguments of [`reconresnet`](#reconresnet) (same defaults, except `connect_mode`), plus:

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `connect_mode` | `w_parallel` | `serial`, `parallel` or `w_parallel` |
| `inner_norm_ksp` | `true` | Divide the k-space by its peak inside the k-space network, multiply back after |
| `legacy_norm` | `false` | The peak of the whole batch, as the original, instead of one per sample |
| `complex_norm` | `rms` | Normalisation of the complex layers: `none` (the original), `instance`, `rms`, `batch` |

### ksp-reconresnet

**Problem.** Reconstruct complex k-space with a complex-valued ReconResNet that works directly on the measured data.

**Idea.** The network restores the measured k-space `y` (divided by its peak), then the operator's `backproject` gives the image.
`img_out_mode: 2` returns the magnitude, 1 the complex image. With `under_replace: true` it predicts only the missing samples and keeps the
measured ones. The layers are the original ones. In a comparison on one data set `rms` normalisation failed here, so `complex_norm`
defaults to `none` ([details](../complex-normalisation.md)).

| | |
| --- | --- |
| Input | `x0`: the complex image `(B, 1, H, W)`; `y`: the measured complex k-space of the same shape (the operator's mask is applied) |
| Output | `(B, 1, H, W)`, real magnitude (`img_out_mode` 2) or complex (1) |
| Physics, prior | yes (`cartesian` operator with `mask`), no |
| Declared | MRI; recon; 2D and 3D; Cartesian; k-space domain; complex; single coil only; memory medium |
| Recipes | reproduces-paper: `ksp-reconresnet-paper` |
| Weights | none |
| Paper | ISMRM 2021 abstract #1757 (the registry's reference) |
| Limits | Single coil. In the comparison of the normalisation page (one mask, one data set, 600 steps, original layers) it reached 19.5 dB, where the zero-filled input has 27.9 dB. Without `y` it takes the FFT of `x0`, which must then be complex |

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `img_out_mode` | 2 | 2: magnitude image, 1: complex image |
| `n_channels` | 1 | Complex channels |
| `res_blocks` | 14 | Residual blocks |
| `starting_nfeatures` | 64 | Filters of the first convolution |
| `updown_blocks` | 0 | Down-sampling blocks |
| `is_relu_leaky` | `true` | Adaptive modReLU (`true`) or zReLU |
| `do_batchnorm` | `false` | Complex batch normalisation |
| `res_drop_prob` | 0.2 | Dropout in the residual blocks |
| `out_act` | `relu` | `sigmoid`, `relu` (the complex activation), `tanh` or `null` |
| `forwardV` | 0 | As in `reconresnet` |
| `upinterp_algo` | `sinc` | Up-sampling mode |
| `post_interp_convtrans` | `false` | As in `reconresnet` |
| `is3D` | `false` | 3D layers |
| `under_replace` | `false` | Keep the measured samples; needs the mask |
| `inner_norm_ksp` | `true` | Divide the k-space by its peak inside |
| `complex_weights` | `true` | Complex weights |
| `legacy_norm` | `false` | One peak for the whole batch |
| `complex_norm` | `none` | `none`, `instance`, `rms` or `batch` |

## PD-Net, PD-UNet and the Fourier variants

All four are one class, `PrimalDualNetwork`, registered with different defaults. They are learned primal-dual networks: the network
unrolls `n_iterations` steps. In each, a dual block updates a measurement-space variable from the forward projection of the current
image, and a primal block updates the image from the back-projection of the dual variable. The operator is not part of the
network. It comes in as `physics`, and only `physics.transform` (or `A`) and `physics.backproject` are used. This is why the same
class works for CT sinograms, radial MRI sinograms, Cartesian k-space and super-resolution.

Common to all four:

| | |
| --- | --- |
| Input | `x0` `(B, 1, ...)` and `y` `(B, 1, ...)`, both with exactly one channel. In super-resolution their grids may differ |
| Output | `(B, 1, ...)` on the grid of `x0` |
| Physics, prior | yes, no |
| Weights | none |
| Limits | One channel only (single coil: use the coil-combined image or `multicoil`). High memory; 3D training needs `checkpointing: true`. A "unet" primal needs every spatial size of at least 8 |

Arguments (all four):

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `n_primary` | 5 (PD-UNet: 4) | Image channels kept between iterations |
| `n_dual` | 5 | Measurement channels kept between iterations |
| `n_iterations` | 10 (PD-UNet: 2) | Unrolled iterations |
| `primal` | `conv` (PD-UNet: `unet`) | Primal block: three convolutions, or a U-Net (depth 4, 32 features) |
| `init` | `zeros` (PD-UNet: `x0`) | First image: zeros or `x0` |
| `dim` | 2 | 2 or 3 |
| `complex_primal`, `complex_dual` | `false`, `false` (Fourier: `complex_dual` true) | Complex layers. A complex primal needs a complex dual; `complex_dual` must match the dtype of `y` |
| `complex_activation` | `cmodrelu` | `cmodrelu` or `crelu`, in complex convolution blocks |
| `kernel_size` | 3 | Odd; of the dual blocks and the `conv` primal; the U-Net keeps 3 |
| `residual` | `true` | Blocks add their input; `false` gives the blocks of the original `pd2.py` |
| `image_factor` | 1.0 | Typical image intensity; the blocks see images divided by it. The CT recipes use 0.025394852084501224 (attenuation in 1/mm) |
| `y_norm` | `zscore` (Fourier: `magmax`) | Normalisation of `y`: `zscore` per sample, `zscore-column` (one mean and deviation per detector column, the cone-beam original), `magmax` (largest magnitude) |
| `output_abs` | `false` | Return the magnitude |
| `primal_padding` | `replicate` in 2D, `zeros` in 3D | Borders of the `conv` primal |
| `angular_padding` | `circular` | `circular` wraps the angle axis (right for full scans); `replicate` for limited-angle data and when the measurement is an image |
| `masked` | `false` | Fourier operators apply the sampling mask inside the network; `false` is the original behaviour |
| `checkpointing` | `false` | Recompute blocks in the backward pass, for 3D training |

### pd-net

**Problem.** Reconstruct CT or radial MRI from few or incomplete projections; or super-resolution when the "measurement" is a
low-resolution image.

**Idea.** Convolutional primal blocks (three convolutions) and convolutional dual blocks, `n_iterations` unrolled steps (10 by default).
The sinogram is the dual variable.

| | |
| --- | --- |
| Input | `x0` `(B, 1, H, W)` or `(B, 1, D, H, W)`, and a real `y`: a sinogram `(B, 1, detectors, angles)`, cone-beam `(B, 1, rows, angles, columns)`, or an image |
| Output | `(B, 1, ...)` real, on the grid of `x0` |
| Physics, prior | yes, no |
| Declared | MRI and CT; recon, sr; 2D, 3D; radial, parallel, fan, cone, image sampling; dual or image domain; real; single coil; memory high |
| Recipes | tested: `pcct-pd-net`; reproduces-paper: `pd-net-ct-fan-paper`, `pd-net-ct-parallel-paper` |
| Weights | none |
| Paper | Sinogram upsampling using Primal-Dual UNet for undersampled CT and radial MRI reconstruction, Neural Networks 2023, DOI 10.1016/j.neunet.2023.08.004 |
| Limits | see the common table above. `y_norm` is `zscore` |

Arguments: those of the common table, with the defaults of its first column (`n_primary` 5, `n_iterations` 10, `primal` `conv`, `init` `zeros`,
`y_norm` `zscore`, real dual and primal).

### pd-unet

**Problem.** The same as `pd-net`, with a cheaper network.

**Idea.** A U-Net (depth 4, 32 features, batch normalisation, linear up-sampling) in the primal block, started from `x0`, and by default only
two iterations.

| | |
| --- | --- |
| Input, output | as `pd-net` |
| Physics, prior | yes, no |
| Declared | the same as `pd-net` |
| Recipes | tested: `pd-unet-ct-fan-sparse-view`, `pd-unet-ct-fan-limited-angle`, `pd-unet-ct-fan-limited-view`, `pd-unet-ct-fan-truncated`, `pd-unet-ct-cone-sparse-view`, `pcct-pd-unet`; reproduces-paper: `pd-unet-ct-fan-paper`, `pd-unet-ct-parallel-paper`, `pd-unet-ct-cone-paper`, `pd-unet-mri-radial-sinogram-paper` |
| Weights | none |
| Paper | the Neural Networks 2023 paper above; the cone-beam variant: Primal-Dual UNet for Sparse View Cone Beam Computed Tomography Volume Reconstruction, MIDL 2022 (short paper) |
| Limits | every spatial size at least 8 |

Arguments: those of the common table, with `n_primary` 4, `n_iterations` 2, `primal` `unet`, `init` `x0`.

```yaml
model:
  arch: pd-unet
  arch_args: {image_factor: 0.025394852084501224, angular_padding: replicate}   # limited-angle fan beam
  physics: {type: ct-fan, ...}        # see the operators page
```

!!! note
    The cone-beam operator needs the optional ASTRA package and a GPU. Without them the cone-beam recipes cannot run.

### fourier-pdnet

**Problem.** Reconstruct complex-valued Cartesian MRI where the phase matters (the Scientific Reports 2025 paper uses MR thermometry),
and super-resolution of CT through the Fourier transform of the image.

**Idea.** The `pd-net` with the dual variable in k-space: complex, normalised by its largest magnitude (`y_norm: magmax`). With
`complex_primal: true` the image is complex too, and `output_abs: true` returns the magnitude. The paper's model numbers are kept as legacy
model IDs 3, 4, 6, 33 and 44. `build_model(3)` and `get_arch(3)` accept them, and so does `weights add --arch 3`.

| | |
| --- | --- |
| Input | `x0` complex `(B, 1, H, W)`; `y` complex k-space of the same shape (the mask is applied) |
| Output | real magnitude, or complex with `complex_primal: true` and `output_abs: false` |
| Physics, prior | yes, no |
| Declared | MRI and CT; recon, sr; 2D, 3D; Cartesian or image sampling; dual or image domain; real or complex; single coil; memory high |
| Recipes | tested: `fourier-pdnet-2d-cartesian-complex`, `pcct-fourier-pdnet`; reproduces-paper: `fourier-pdnet-thermometry-varden2d10` |
| Weights | none |
| Paper | Complex-valued neural networks to speed-up MR thermometry during hyperthermia using Fourier PD and PDUNet, Scientific Reports 2025, DOI 10.1038/s41598-025-96071-x |
| Limits | CT enters only as super-resolution, through the `sr-ct-fourier` operator |

Arguments: those of the common table, with `complex_dual` `true` and `y_norm` `magmax` as defaults, and the rest as `pd-net`.
With `masked: false` (the original) the network does not apply the sampling mask inside; the measured `y` already has it.

### fourier-pdunet

**Problem.** As `fourier-pdnet`, with the cheaper U-Net primal block.

**Idea.** `pd-unet` with the Fourier dual. Legacy model IDs 5, 7, 11, 55, 111, 555, 1111 and 556 (the last three use 10 or 5 iterations and
are large).

| | |
| --- | --- |
| Input, output | as `fourier-pdnet` |
| Physics, prior | yes, no |
| Declared | the same as `fourier-pdnet` |
| Recipes | tested: `pcct-fourier-pdunet`; reproduces-paper: `fourier-pdunet-thermometry-varden2d10` |
| Weights | none |
| Paper | the Scientific Reports 2025 paper above |
| Limits | as `fourier-pdnet`, and every spatial size at least 8 |

Arguments: those of the common table, with `n_primary` 4, `n_iterations` 2, `primal` `unet`, `init` `x0`, `complex_dual` `true`, `y_norm` `magmax`.

## DDoS family

The U-Nets, DenseNet and SRCNN of the dynamic-MRI super-resolution papers. All are 3D (`unet3d` and `unet-mss` also 2D), take an
image, and do not need physics.

### unet3d

**Problem.** Image-to-image regression for super-resolution, reconstruction or denoising: the workhorse baseline.

**Idea.** A U-Net with average pooling. The decoder resizes to the size of each skip connection, so any
input size works. With `up_mode: upsample` it is a resize and a 1x1 convolution (DDoS-UNet); with `upconv` a transposed convolution.

| | |
| --- | --- |
| Input, output | `(B, in_channels, D, H, W)` in, `(B, n_classes, D, H, W)` out; with `is3D: false` 2D. An odd size (15, 17, 19) works |
| Physics, prior | no, no |
| Declared | any modality; recon, sr, denoise; 2D and 3D; real; memory medium |
| Recipes | tested: `pcct-unet3d`, `unet3d-sr-image-3d`, `unet3d-sr-kspace-3d`, `unet3d-sr-cross-scale`; reproduces-paper: `ftdyn-unet3d-paper`, `ftdyn-subject-finetune`, `unet3d-beyondnyquist-paper` |
| Weights | 1: `unet3d/mri-sr-3d-centre6p25-chaos` (CHAOS, licence CC-BY-NC-SA-4.0) |
| Paper | Fine-tuning deep learning model parameters for improved super-resolution of dynamic MRI with prior-knowledge, Artificial Intelligence in Medicine 2021, DOI 10.1016/j.artmed.2021.102196 |
| Limits | memory grows with `wf` and volume size; train on patches |

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `in_channels` | 1 | Input channels |
| `n_classes` | 1 | Output channels |
| `depth` | 3 | Number of levels |
| `wf` | 6 | log2 of the filters of the first level (6 gives 64) |
| `padding` | `true` | Padded convolutions (same size) |
| `batch_norm` | `false` | Batch normalisation after each convolution |
| `up_mode` | `upconv` | `upconv` or `upsample` |
| `dropout` | `false` | Dropout at the bottom |
| `is3D` | `true` | `false` for the 2D network (the name is historical) |

### ddos-unet

**Problem.** Super-resolution of a dynamic 3D MRI series that uses the previous time point (or a static scan) as prior knowledge.

**Idea.** `unet3d` with `up_mode: upsample` and two input channels. The engine gives `[x0, prior]` and the weights of the original
expect `[prior, current]`, so the class flips the channels. At inference the prior of time point *t* is the result for *t - 1*, and
the first prior is a static scan (`patternenhancer infer --prior`).

| | |
| --- | --- |
| Input, output | `(B, 2, D, H, W)` in, `(B, 1, D, H, W)` out |
| Physics, prior | yes in the recipes (`sr-kspace`), a prior is required |
| Declared | any modality; sr; 3D and 3D+t; real; memory medium |
| Recipes | tested: `ddos-unet-dynamic-sr`; reproduces-paper: `ddos-unet-paper` (`depth: 3, wf: 6, padding: true`) |
| Weights | none |
| Paper | DDoS-UNet: Incorporating Temporal Information Using Dynamic Dual-Channel UNet for Enhancing Super-Resolution of Dynamic MRI, IEEE Access 2024, DOI 10.1109/ACCESS.2024.3427674 |
| Limits | `in_channels` must be 2. Needs the prior at inference |

Arguments: `in_channels` (2, fixed), `n_classes` (1), `up_mode` (`upsample`), and `depth`, `wf`, `padding`, `batch_norm`, `dropout`, `is3D`
of [`unet3d`](#unet3d).

!!! note
    `capability.needs_physics` is `false` for `ddos-unet`: the network itself is called as `net(x0)`. The operator of the recipe only
    simulates the low-resolution input.

### unet-mss

**Problem.** The same as `unet3d`, with deeper supervision for super-resolution.

**Idea.** A U-Net with multi-scale supervision: side outputs from the up path are resized to the output and added to the loss.
In training mode it returns `(out, side_outputs)`. `aux_loss` weighs the side losses by `mss_coeff`, which sums to 1 and favours the
finer scales.

| | |
| --- | --- |
| Input, output | as `unet3d` |
| Declared | any modality; recon, sr, denoise; 2D and 3D; real; memory medium |
| Recipes | tested: `pcct-unet-mss`; reproduces-paper: `unet-mss-beyondnyquist-paper` |
| Weights | none |
| Paper | Beyond Nyquist: A Comparative Analysis of 3D Deep Learning Models Enhancing MRI Resolution, Journal of Imaging 2024, DOI 10.3390/jimaging10090207 |
| Limits | `mss_level` and `mss_fromlatent` must fit `depth`, or building fails with a message. `mss_interpb4: true` is memory-hungry |

Arguments: `in_channels`, `n_classes`, `depth`, `wf`, `padding`, `batch_norm`, `up_mode` (default `upconv`), `dropout`, `is3D` as in
[`unet3d`](#unet3d), and:

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `mss_level` | 2 | Number of side outputs |
| `mss_fromlatent` | `true` | Take the first side output from the latent layer |
| `mss_up` | `nearest` | Resize mode of the side outputs (the paper says nearest neighbour; the original code defaulted to trilinear) |
| `mss_interpb4` | `false` | Resize before the 1x1 convolution (the original's evaluation setting) |

### unet-vseg

**Problem.** A 3D U-Net with deep supervision, built for vessel segmentation; here used as a regression network. It is also the
backbone of a perceptual loss.

**Idea.** Five levels, max pooling, nearest up-sampling, batch normalisation. In training mode it returns `(out, [d3_out, d4_out])`
and `aux_loss` weights the two side outputs 2/3 and 1/3 after resizing to the target. These weights are new: the original scripts
never implemented the deep-supervision loss.

| | |
| --- | --- |
| Input, output | `(B, in_ch, D, H, W)` in, `(B, out_ch, D, H, W)` out |
| Declared | any modality; recon, sr, denoise; 3D; real; memory high |
| Recipes | none |
| Weights | none |
| Paper | the Artificial Intelligence in Medicine 2021 paper above (DOI 10.1016/j.artmed.2021.102196) |
| Limits | sizes must be divisible by 16 (18 gives a size mismatch) |

Arguments: `in_ch` (1), `out_ch` (1), `n1` (64: filters of the first level, doubling at each of five levels).

### densenet3d

**Problem.** Image-to-image regression with a 3D DenseNet.

**Idea.** The 3D DenseNet (BC) of the 3D-ResNets repository, with a 7x7x7 stem, no pooling and a 1x1x1 head, so the output
has the size of the input.

| | |
| --- | --- |
| Input, output | `(B, n_input_channels, D, H, W)` in, `(B, num_classes, D, H, W)` out |
| Declared | any modality; recon, sr, denoise; 3D; real; memory high |
| Recipes, weights | none, none |
| Paper | the Artificial Intelligence in Medicine 2021 paper above |
| Limits | with `no_pool: false` the output is smaller than the input (down-sampling is on) |

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `n_input_channels` | 1 | Input channels |
| `conv1_kernel`, `conv1_stride` | 7, 1 | Kernel and stride of the first convolution |
| `no_pool` | `true` | No pooling: output has the input's size |
| `growth_rate` | 32 | Filters added by each dense layer |
| `block_config` | (6, 12, 24, 16) | Dense layers per block |
| `num_init_features` | 64 | Filters of the first convolution |
| `bn_size` | 4 | Bottleneck width factor |
| `drop_rate` | 0 | Dropout in the dense layers |
| `num_classes` | 1 | Output channels |
| `depth` | `null` | 121, 169, 201 or 264: takes `block_config` of that DenseNet |

### srcnn3d

**Problem.** Super-resolution on a coarse grid: the network enlarges the volume by `scale_factor`.

**Idea.** A 3D SRCNN with residual blocks and a shuffle step (a reshape of channels into voxels). `version` 1 makes one channel
per voxel of the scale block. 2 and 3 enlarge axis by axis (3 adds a convolution between). In training mode it returns the
intermediate volume as well, for an auxiliary loss.

| | |
| --- | --- |
| Input, output | `(B, 1, D, H, W)` in, `(B, 1, D*s0, H*s1, W*s2)` out (16 gives 32 for `scale_factor` 2) |
| Declared | any modality; sr; 3D; real; memory low |
| Recipes, weights | none, none |
| Paper | the Artificial Intelligence in Medicine 2021 paper above |
| Limits | only `n_channels: 1` works |

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `n_channels` | 1 | Must be 1 |
| `scale_factor` | 2 | An integer, or one per axis, for example `[2, 1, 1]` |
| `num_features` | 32 | Filters in the hidden layers |
| `kernel_size`, `stride` | 3, 1 | Convolution parameters |
| `version` | 1 | 1, 2 or 3 |

### thisnewnet

**Problem.** Super-resolution of thick-slice data: an in-plane U-Net and a slice-wise SRCNN3D.

**Idea.** The U-Net improves the in-plane image, the SRCNN3D then enlarges the slice axis. With `sliceup_first` the slices are enlarged
first and only the output is supervised.

| | |
| --- | --- |
| Input, output | `(B, 1, D, H, W)` in, `(B, 1, D*s0, H, W)` out for `scale_factor` `(s0, 1, 1)` |
| Declared | any modality; sr; 3D; real; memory medium |
| Recipes, weights | none, none |
| Paper | the Artificial Intelligence in Medicine 2021 paper above |
| Limits | `scale_factor` has no default |

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `scale_factor` | required | Per axis, for example `[2, 1, 1]` |
| `in_channels`, `n_classes` | 1, 1 | Channels |
| `depth` | 3 | Depth of the U-Net |
| `batch_norm` | `false` | Batch normalisation in the U-Net |
| `up_mode` | `upsample` | `upconv` or `upsample` |
| `dropout` | 0.0 | Dropout at the bottom of the U-Net |
| `num_features` | 64 | Filters of the SRCNN and (as log2) of the U-Net |
| `sliceup_first` | `false` | Enlarge the slices first |
| `loss_slice_count` | 2 | More than 1 adds the loss on the SRCNN's intermediate volume |
| `loss_inplane` | `true` | Add the in-plane loss on the U-Net output |

## Super-resolution networks

The models of the Beyond Nyquist paper. All are 3D, real, work on an image and need no physics. Paper for all five: Beyond Nyquist: A
Comparative Analysis of 3D Deep Learning Models Enhancing MRI Resolution, Journal of Imaging 2024, DOI 10.3390/jimaging10090207. None has
published weights. `unet-mss` is described above.

### rrdb

**Problem.** Super-resolution of a 3D volume with a small network (246,865 parameters at the defaults).

**Idea.** A first convolution, three residual dense blocks with feature fusion (each block sees the outputs of the earlier ones),
and a 1x1x1 convolution that fuses all of them.

| | |
| --- | --- |
| Input, output | `(B, 1, D, H, W)` in and out |
| Declared | any modality; sr, recon, denoise; 3D; real; memory medium |
| Recipes | tested: `pcct-rrdb`; reproduces-paper: `rrdb-beyondnyquist-paper` |
| Limits | with `featureFusion: false` it builds three chained blocks (the original crashed there) |

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `nChannels` | 1 | Input channels |
| `nDenseLayers` | 6 | Dense layers per block |
| `nInitFeat` | 6 | Features of the first convolution and of each block |
| `GrowthRate` | 12 | Filters added by each dense layer |
| `featureFusion` | `true` | Concatenate the outputs of the earlier blocks |
| `kernel_config` | (3, 3, 3, 3) | Kernels of the first convolution and the three blocks |

### multiscale

**Problem.** The same as `rrdb`, with branches of different receptive field.

**Idea.** Three parallel branches with kernels 7, 5 and 3, each a convolution and a residual dense block, fused by a 1x1x1 convolution
and a ReLU. The growth rate of the first two branches is fixed at 6 as in the original.

| | |
| --- | --- |
| Input, output | `(B, 1, D, H, W)` in and out |
| Declared | any modality; sr, recon, denoise; 3D; real; memory medium |
| Recipes | none |

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `nChannels` | 1 | Input channels |
| `nDenseLayers` | 6 | Dense layers per block |
| `nInitFeat` | 6 | Features of each branch |
| `GrowthRate` | 12 | Growth rate of the third branch |
| `kernel_config` | (7, 5, 3) | Kernel of each branch |

### spsr

**Problem.** Super-resolution that keeps edges.

**Idea.** Structure-preserving super-resolution with a gradient branch (SPSR_GG): two RRDB-like branches, one on the image and one on
its Sobel gradient map, fused at the end. In training mode it returns `(out, edge_out)`, and the auxiliary loss compares the gradient
branch with the Sobel map of the target. That loss is new: the original left it out of its training script. 493,754 parameters at the defaults.

| | |
| --- | --- |
| Input, output | `(B, 1, D, H, W)` in and out |
| Declared | any modality; sr, recon, denoise; 3D; real; memory high |
| Recipes | reproduces-paper: `spsr-beyondnyquist-paper` |

Arguments: `nChannels`, `nDenseLayers`, `nInitFeat`, `GrowthRate`, `kernel_config` (3, 3, 3, 3) as in [`rrdb`](#rrdb), and
`sobel_size` (3: size of the Sobel kernel).

### beyondnyquist-unet

**Problem.** The first U-Net of the Beyond Nyquist repository. It is not the "UNet" of the paper's tables (that is `unet3d`).

**Idea.** A fixed five-level 3D U-Net with max pooling, transposed convolutions, batch normalisation and one shared PReLU.

| | |
| --- | --- |
| Input, output | `(B, in_channel, D, H, W)` in, `(B, out_channel, D, H, W)` out |
| Declared | any modality; sr, recon, denoise; 3D; real; memory high |
| Recipes, weights | none, none |
| Limits | sizes must be divisible by 32 (16 fails) |

Arguments: `in_channel` (1), `out_channel` (1), `filters` (8: filters of the first level; the original has no default, 8 is its notebook's value).

### beyondnyquist-densenet

**Problem.** The 3D DenseNet of the Beyond Nyquist repository (the first experiments of that paper). It is not `densenet3d`.

**Idea.** Dense blocks at full resolution, transitions that halve the channels, a 1x1x1 convolution and a ReLU.

| | |
| --- | --- |
| Input, output | `(B, 1, D, H, W)` in and out |
| Declared | any modality; sr, recon, denoise; 3D; real; memory high |
| Recipes, weights | none, none |

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `n_input_channel` | 1 | Input channels |
| `growth_rate` | 12 | Filters added by each dense layer |
| `block_config` | (6, 12, 24, 16) | Dense layers per block |
| `num_init_features` | 64 | Filters of the first convolution |
| `bottle_neck_size` | 4 | Bottleneck width factor |

## ShuffleUNet family

### shuffleunet

**Problem.** Super-resolution of diffusion-weighted MRI, and a general image-to-image network.

**Idea.** A U-Net in which the down-sampling is a pixel unshuffle (voxels move into channels) and the up-sampling a pixel shuffle, with a
four-way convolution "wavelet" decomposition on every level. The defaults are the 106,957,377-parameter model of the papers.

| | |
| --- | --- |
| Input, output | `(B, in_ch, D, H, W)` in, `(B, out_ch, D, H, W)` out; `d: 2` for `(B, in_ch, H, W)` |
| Physics, prior | no, no |
| Declared | any modality; recon, sr, denoise; 2D and 3D; real; memory high |
| Recipes | tested: `pcct-shuffleunet`; reproduces-paper: `shuffleunet-beyondnyquist-paper`, `shuffleunet-eusipco-paper` |
| Weights | none |
| Paper | ShuffleUNet: Super resolution of diffusion-weighted MRIs using deep learning, EUSIPCO 2021, DOI 10.23919/EUSIPCO54536.2021.9615963 |
| Limits | sizes must be divisible by `2**n_levels` (18 with 2 levels fails, 20 works). Large: the default needs a lot of memory. In 3D the original's pixel shuffle is not the exact inverse of the unshuffle: it is kept so that the original weights stay valid |

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `d` | 3 | Spatial dimensions, 2 or 3 |
| `in_ch`, `out_ch` | 1, 1 | Channels |
| `num_features` | 64 | Filters of the first level; doubles at each level |
| `n_levels` | 3 | Down-sampling levels |
| `kernel_size` | 3 | Convolution kernel |
| `stride` | 1 | Convolution stride (keep 1) |

## Motion correction

### centre-ksp-moco

**Problem.** Estimate a motion-free, low-resolution image from the centre of k-space of a motion-corrupted Cartesian slice.

**Idea.** The centre of k-space (default a quarter per axis, rounded to what the down-sampling blocks divide) is cut out, normalised and
passed through a ReconResNet: real, with real and imaginary parts as channels, or complex with `complex_moconet: true`. The result is
padded back to the image size and its magnitude is normalised to a maximum of 1. In training the target is the truth at the same
low resolution (`aux_loss`).

| | |
| --- | --- |
| Input, output | `(B, 1, H, W)` image in; a magnitude image of the same size with maximum 1 out |
| Physics, prior | no, no (the recipe uses the `motion` simulator, which makes the corrupted image) |
| Declared | MRI; moco; 2D and 3D; Cartesian; k-space domain; real or complex; single or multi coil; memory medium |
| Recipes | reproduces-paper: `centre-ksp-moco-paper` (legacy model ID 8; ID 9 is `complex_moconet: true`) |
| Weights | none |
| Paper | none in the registry. The recipe notes say that no publication states these hyperparameters |
| Limits | The complex network must be trained with `out_act: null, do_batchnorm: true`: with the original defaults (56 blocks, no normalisation) its output is NaN from the first step. The k-space centre must be divisible by `2**updown_blocks`, or set `post_interp_convtrans: true` |

Arguments: those of [`reconresnet`](#reconresnet), with `res_blocks` 56 and `out_act` `tanh`, and:

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `complex_moconet` | `false` | A complex k-space network instead of the real one |
| `inner_norm_ksp` | `true` | Peak normalisation inside the complex network |
| `crop` | `null` | Size of the k-space centre: an integer or `[H, W]` |
| `legacy_norm` | `false` | One peak for the whole batch |

### moco-reco

**Problem.** Motion correction followed by reconstruction at full resolution.

**Idea.** `centre-ksp-moco` produces a corrected low-resolution image; a ReconResNet then restores the full image. As in the original
the motion network always has 56 residual blocks. `res_blocks` and `out_act` are those of the reconstruction network.

| | |
| --- | --- |
| Input, output | `(B, 1, H, W)` in and out; training returns `(image, corrected)` |
| Declared | MRI; moco; 2D and 3D; Cartesian; dual domain; real; single or multi coil; memory high |
| Recipes | reproduces-paper: `moco-reco-paper` (legacy model ID 10) |
| Weights, paper | none, none in the registry |

Arguments: those of `centre-ksp-moco`, with `res_blocks` 14 and `out_act` `sigmoid`.

## DeepInverse and plug-and-play

These two wrap networks of the [DeepInverse](https://github.com/deepinv/deepinv) package (BSD-3-Clause). They work with the `sr-ct`
operator, which measures a thick-slice, blurred image. Both refuse to run on random weights: pass `pretrained`, or load a weight folder.

!!! note
    `pretrained: true` downloads the published file once (DRUNet from `deepinv/drunet`, RAM from `deepinv/ram`). The weights are not part of
    the lock file's own weights; `patternenhancer weights fetch` copies them for offline use (see [weights](../weights.md)). Both
    files are BSD-3-Clause.

### drunet-pnp

**Problem.** Super-resolution without training: a pretrained Gaussian denoiser as the prior.

**Idea.** Half-quadratic splitting, as in DPIR (the TPAMI 2021 paper below): `iterations` times, a proximal step on `|A x - y|^2` (conjugate
gradients on the operator), then DRUNet as denoiser. The noise falls from `start_hu` to `noise_hu` in equal ratios. With `dim: 2` every
slice of the planes in `planes` is denoised and the planes are averaged. With `dim: 3` a 3D network is started from the 2D weights.

| | |
| --- | --- |
| Input, output | `x0` `(B, 1, [D,] H, W)` and `y` the low-resolution image; the output has the grid of `x0` |
| Physics, prior | yes, no |
| Declared | any modality; sr; 2D and 3D; image sampling; real; memory high |
| Recipes | experimental: `pcct-drunet-pnp` |
| Weights | DRUNet (`drunet_deepinv_gray_finetune_26k.pth`, BSD-3-Clause) from the DeepInverse repository, not trained here |
| Paper | Plug-and-Play Image Restoration with Deep Denoiser Prior, IEEE TPAMI 2021, DOI 10.1109/TPAMI.2021.3088914; the package: DeepInverse (see `CITATION.cff`) |
| Limits | `dim: 3` has seen no 3D data: a start for fine-tuning, not a denoiser. Complex measurements are refused |

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `pretrained` | `null` | A file with the 2D weights, or `true` to download them |
| `dim` | 2 | 2 or 3 |
| `planes` | (-3, -2, -1) | Axes across the slices that are denoised and averaged (-3 axial, -2 coronal, -1 sagittal) |
| `iterations` | 8 | Splitting iterations |
| `noise_hu` | 20.0 | Noise level at the last iteration, in HU; must satisfy `0 < noise_hu <= start_hu` |
| `start_hu` | 800.0 | Noise level at the first iteration, in HU |
| `lam` | 0.23 | Weight of the prior (DPIR's lambda) |
| `window_hu` | 4095.0 | Width of the HU window that the network sees as [0, 1] |
| `batch_size` | 64 | Slices per forward pass |

### ram

**Problem.** Super-resolution with a generalist pretrained network, zero-shot or fine-tuned.

**Idea.** The Reconstruct Anything Model is a 2D network that takes the operator as an input. A volume is solved
as coronal and as sagittal slices, which both hold the through-plane direction, and the two results are averaged.

| | |
| --- | --- |
| Input, output | `x0` and `y` as above; `y` of 4 dimensions is solved directly |
| Physics, prior | yes (`sr-ct` only), no |
| Declared | any modality; sr; 2D and 3D; image sampling; real; memory high |
| Recipes | experimental: `pcct-ram` |
| Weights | `ram.pth.tar` from the DeepInverse repository |
| Paper | arXiv 2503.08915 (the registry's reference) |
| Limits | It raises an error for any operator but `sr-ct`, and needs the slices along the first axis (`slice_axis: -3`). The in-plane axis across the slices is only interpolated, so in-plane blur is removed in one of the two directions by each half of the average: train a 3D model if in-plane sharpening matters |

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `pretrained` | `null` | A file, or `true` to download |
| `noise_hu` | 20.0 | Noise of the low-resolution image, in HU |
| `window_hu` | 4095.0 | Width of the HU window of the recipe |
| `batch_size` | 64 | Slices per forward pass |

## Diffusion

### diffusion-diffpir

**Problem.** A posterior sample for any linear inverse problem, with a diffusion-style sampler.

**Idea.** DiffPIR (the CVPR Workshops 2023 paper below) through DeepInverse's sampler: `iterations` steps of denoising, a data-consistency
proximal step and diffusion noise, starting from the operator's `x0`. This is an interface only. There are no default weights and no
claim about quality. The denoiser is DeepInverse's DRUNet, a Gaussian denoiser, not a diffusion model trained on this task. Complex
images are handled as two channels, so use `representation: channels` in the recipe.

| | |
| --- | --- |
| Input, output | `x0` `(B, C, H, W)` and `y`; the output has the shape of `x0` |
| Physics, prior | yes, no |
| Declared | any modality; recon, sr, denoise; 2D; image, k-space or sinogram domain; real; single or multi coil; memory medium |
| Recipes, weights | none, none (DRUNet weights with `pretrained: true`, or your own file) |
| Paper | Denoising Diffusion Models for Plug-and-Play Image Restoration, CVPR Workshops 2023, DOI 10.1109/CVPRW59228.2023.00129 |
| Limits | 2D only. The sample depends on `seed`; the global generator is left as it was |

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `pretrained` | `null` | A file with DRUNet weights (1 channel in, 1 out), or `true` to download DeepInverse's |
| `iterations` | 20 | Sampler steps |
| `sigma` | 0.05 | Noise standard deviation of the data, for images in [0, 1] |
| `zeta` | 0.1 | Noise injection of DiffPIR, 0 to 1 |
| `lambda_` | 7.0 | Weight of the data fidelity |
| `seed` | 0 | Seed of the sample |

## Baseline without training

### interpolation

**Problem.** The floor that every super-resolution model must beat.

**Idea.** Resamples the low-resolution image `y` to the operator's grid, at the true sample positions. No parameters, no training.

| | |
| --- | --- |
| Input, output | `y` on the operator's low-resolution grid, the output on the high-resolution grid |
| Physics, prior | yes (an operator that measures a low-resolution image, such as `sr-ct`), no |
| Declared | any modality; sr; 2D and 3D; image sampling; real; memory low |
| Recipes | experimental: `pcct-interpolation` (use `patternenhancer pcct zero-shot`) |
| Weights, paper | none, none |
| Limits | complex measurements, or a `y` that is not on the low-resolution grid, are refused |

| `arch_args` | Default | Meaning |
| --- | --- | --- |
| `mode` | `linear` | `linear` (trilinear in 3D), `cubic` (Keys), `lanczos` (three lobes) or `sinc` (periodic, by the Fourier transform) |

## Reading the registry from Python

```python
from patternenhancer.Bridge.Registry import architectures

arch = architectures()["reconresnet"]
print(arch.capability.task, arch.capability.dim, arch.capability.needs_physics, arch.paper)
```

The [Python interface](python-api.md) describes `query`, which matches a setting against architectures, recipes and weights. The page
[extending](extending.md) shows how to add an architecture.
