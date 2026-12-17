# Loss functions

Research use only. Not a medical device.

This page lists the eleven losses that you can name in `model.loss`. For each one it gives the options, what the loss expects as
input (2D or 3D, real or complex, which scale), a YAML snippet, and the errors you may meet. It also explains what the training
engine does to the images before a loss sees them, how to use the perceptual loss with its pretrained weights, and how to combine
several terms.

Values on this page come from random tensors and from a tiny engine on phantoms. They show that a
loss runs and what it returns on random input. They are not reference values for real data.

## Use a loss

`model.loss` is a name, or a dictionary with `type` and the options of the loss:

```yaml
model:
  loss: l1                                  # a name
---
model:
  loss: {type: ssim, dim: 3}                # a name and options
```

On the command line:

```bash
patternenhancer train --config my-recipe.yaml --output w --model.loss=mse
patternenhancer train --config my-recipe.yaml --output w --model.loss='{type: mixed-gradient, lam: 0.5}'
```

A loss is a callable `loss(out, target)` that returns one number. You can also build one in Python:

```python
import torch
from patternenhancer.Engineering.losses import build_loss, LOSSES

sorted(LOSSES)
# ['complex-l1', 'l1', 'magnitude-phase', 'mixed-gradient', 'mse', 'msssim', 'perceptual', 'restoration', 'rmse', 'ssim', 'ssim3d-legacy']
loss = build_loss({"type": "mixed-gradient", "lam": 0.5})
loss(torch.rand(1, 1, 16, 32, 32), torch.rand(1, 1, 16, 32, 32))      # tensor(0.3449)
```

An unknown name stops with `unknown loss 'foo'; known: ...`.

## What the loss sees

The engine does not give the loss your raw images. It first brings the network's output and the ground truth to the same form
and scale:

| `model.representation` | Network output | What `out` and `target` are in the loss |
| --- | --- | --- |
| `magnitude` (default) | real, 1 channel | real tensors `(B, 1, ...)`, the truth as magnitude |
| `channels` | real, 2 channels (real and imaginary parts) | real tensors `(B, 2, ...)`. A complex truth is split the same way; a real truth gets a zero imaginary channel |
| `complex` | complex | complex tensors `(B, 1, ...)` |

The shapes that the loss receives from a small model:

```text
magnitude (default)   out (2, 1, 32, 32) float32     target (2, 1, 32, 32) float32
channels              out (2, 2, 32, 32) float32     target (2, 2, 32, 32) float32
complex               out (2, 1, 32, 32) complex64   target (2, 1, 32, 32) complex64
```

Three consequences:

- With `representation: channels` a loss that is meant for complex numbers (`complex-l1`, `magnitude-phase`) gets real channels. In
  that case `complex-l1` is the same as `l1`, and `magnitude-phase` has no phase to work with. Use these two with
  `representation: complex` (a network that returns complex images).
- A loss for one channel (`ssim`, `msssim`, `restoration`, `ssim3d-legacy`) needs the `magnitude` representation, or `channels` set
  to the real number of channels. See the table below.
- The scale is the scale of the truth, in physical units. With `norm: input` the engine multiplies the network's output back by the
  peak of the input before it calls the loss. MRI volumes are divided by their own maximum when they are read, so the truth is in
  [0, 1], the range that all SSIM-type losses assume (`data_range=1`). With `norm: window` the truth is mapped to [0, 1] by the
  window; with `norm: legacy` the network works in units of the volume maximum. See [train](train.md#intensity-units-and-norm).

The loss is always computed in full precision, even in mixed-precision training. If the network returns a tuple `(image, aux)` in
training (the deeply supervised networks such as `unet-mss`, `spsr`, the DDoS networks), the engine adds `net.aux_loss(aux,
target, loss)`: the same loss on the side outputs, with weights that belong to the network (for `unet-mss` they follow from `mss_level`: the finer scales count more). See [models](models.md).

## The losses

| Name | What it is | Input | Options (default) |
| --- | --- | --- | --- |
| `l1` | Mean absolute error (`torch.nn.L1Loss`) | any shape, real or complex | none |
| `mse` | Mean squared error | any shape, **real only** | none |
| `rmse` | Square root of the MSE | any shape, **real only** | none |
| `ssim` | `1 - SSIM`, data range 1 | 2D `(B, C, H, W)`, or 3D with `dim: 3`; the magnitude is taken for complex input | `channels` (1), `dim` (2), and `win_size`, `win_sigma`, `K`, ... of `pytorch_msssim.SSIM` |
| `msssim` | `1 - MS-SSIM`, data range 1 | as `ssim`, but every image side must be larger than 160 | `channels` (1), `dim` (2), and the options of `pytorch_msssim.MS_SSIM` |
| `restoration` | MS-SSIM and L1 mixed: `alpha (1 - MS-SSIM) + (1 - alpha) L1` | 2D real `(B, C, H, W)`, sides larger than 160 | `alpha` (0.952, see below), `data_range` (1.0), `channels` (1), `win_size` (11), `win_sigma` (1.5) |
| `complex-l1` | `mean abs(Re) + mean abs(Im)` of the difference | complex; for real input it equals `l1` | none |
| `magnitude-phase` | L1 of the magnitudes plus `weight` times the mean wrapped phase error | complex | `weight` (1.0) |
| `mixed-gradient` | MSE plus `lam` times the MSE of the Sobel gradient maps | 2D or 3D, real | `lam` (1.0), `sobel_size` (3) |
| `ssim3d-legacy` | `1 - SSIM3D` of the Beyond Nyquist code (zero padding, whole volume) | 3D `(B, C, D, H, W)`, real | `window_size` (11), `sigma` (1.5) |
| `perceptual` | L1 between features of a frozen network | 2D or 3D, one channel, real | see [below](#perceptual-losses) |

The value of `alpha` in `restoration` is `0.02 / (0.02 + 0.001)`, which is 0.952, the value the original scripts use.

Random input, for orientation only (random images in [0, 1], so the SSIM-based values are near 1):

```text
l1 2D                      0.3298      ssim 2D                 1.0005
l1 3D                      0.3314      ssim, dim 3 (3D input)  0.9812
mse 2D                     0.1624      msssim 2D 192 x 192     0.9224
rmse 2D                    0.4030      restoration 192 x 192   0.8802
mixed-gradient 2D          0.3503      ssim3d-legacy 3D        0.7712
complex-l1 (complex)       1.5828      magnitude-phase         2.0927
```

### l1, mse, rmse

```yaml
model:
  loss: l1        # the default. Also: mse, rmse
```

`l1` is what most recipes use (43 of the 57). `mse` and `rmse` take
real tensors: with a complex tensor, `mse` stops with `"mse_cpu" not implemented for 'ComplexFloat'`. `l1` accepts complex
tensors and returns the mean modulus of the difference.

### ssim and msssim

```yaml
model:
  loss: ssim                                # one channel, 2D
---
model:
  loss: {type: ssim, dim: 3}                # 3D volumes (B, 1, D, H, W)
---
model:
  loss: {type: ssim, win_size: 7}           # a smaller window, passed to pytorch_msssim
```

The loss is `1 - SSIM`; minimising it is the same as maximising SSIM. The data range is fixed to 1, so the images must be in
[0, 1]: use it with `units: max` (the default) or `norm: legacy`. Complex input is replaced by its magnitude. The number of channels
must match `channels`:

```text
ValueError: this SSIM loss is for 1 channel(s), the image has 2: give it `channels`, or use l1 for (real, imaginary) channels
```

Calling a 3D input with the default `dim: 2` gives a PyTorch error about the stride (`expected stride to be a single integer
value or a list of 2 values ...`): set `dim: 3`. `msssim` downsamples four times, so with the default window every side must be
larger than 160, else `AssertionError: Image size should be larger than 160 due to the 4 downsamplings in ms-ssim`. It ran on
`(1, 1, 16, 192, 192)` volumes with `dim: 3`. The ReconResNet paper recipes use `ssim`.

### restoration

```yaml
model:
  loss: restoration
---
model:
  loss: {type: restoration, alpha: 0.5, win_size: 11}
```

A port of the loss of the PD-UNet restoration code: a mix of MS-SSIM and an L1 map smoothed by a Gaussian window. The output is
clamped to `[0, data_range]` for the MS-SSIM term. It works on 2D images, and the sides must be larger than 160, like `msssim`
(on 32 x 32 it stops with the same assertion). No shipped recipe uses it.

### complex-l1 and magnitude-phase

```yaml
model:
  representation: complex
  loss: complex-l1
---
model:
  representation: complex
  loss: {type: magnitude-phase, weight: 0.1}
```

`complex-l1` is `mean(|Re(out - target)|) + mean(|Im(out - target)|)`, as in the Fourier primal-dual paper. The three complex
MRI recipes (`fourier-pdnet-2d-cartesian-complex` and the two thermometry recipes) use it with `representation: complex`.
`magnitude-phase` adds the mean absolute wrapped phase error `|angle(out * conj(target))|`, counted only where the truth is not
zero. On complex random input it gave 2.0927 with the default weight and 0.6779 with `weight: 0.1`. Do not use it with real
channels: the angle of a real number is 0 or pi.

### mixed-gradient

```yaml
model:
  loss: {type: mixed-gradient, lam: 0.5, sobel_size: 3}
```

`MSE(out, target) + lam * MSE(sobel(out), sobel(target))`, with an inverse-distance Sobel kernel in 2D or 3D. The Beyond Nyquist
paper does not state the weight of the gradient term. `lam: 1` is a placeholder from the code, not a published value. Only real
tensors work.

### ssim3d-legacy

```yaml
model:
  loss: ssim3d-legacy
```

`1 - SSIM3D` as in the original super-resolution code: Gaussian window 11 with sigma 1.5, zero padding, and the mean taken
over the whole volume including the borders. `ssim` with `dim: 3` keeps only the valid region, so the two differ at the borders.
Use this one to repeat the Beyond Nyquist recipes (five of them use it). A 2D input gives a convolution error that names the
shapes: use `ssim` for 2D.

## Perceptual losses

`perceptual` compares the features that a frozen network computes for the output and for the target. It sums the L1 distance over
`n_level` levels of the network. The backbone is switched to evaluation mode and has no trainable parameters,
and the target side does not build a graph.

| Option | Default | Meaning |
| --- | --- | --- |
| `loss_model` | `unet3Dds` | Backbone: `unet3Dds` (3D), `unet2D` (2D), `resnext1012D` (2D), `densenet161` (2D) |
| `weights` | none | Path of a state dict (a plain one, or with a `state_dict` key). Required for `unet3Dds` and `unet2D` |
| `pretrained` | `false` | `true`: the ImageNet weights of torchvision, **downloaded**. For `resnext1012D` and `densenet161` only |
| `n_level` | `3` | Levels used. The papers use 3 |
| `resize` | none | Size `[H, W]` (or `[D, H, W]`) both images are resized to before the backbone |
| `mean`, `std` | none | Per-channel normalisation of both images before the backbone |
| `n1` | `64` | Width of the in-house U-Nets (64 for the published ones) |

`resnext1012D` and `densenet161` need exactly one of `weights` and `pretrained: true`. With `weights`, the state dict is that of the
network with a 1-channel first layer and a 33-output head, as the original trained it. With `pretrained: true`, the first
layer is replaced by a 1-channel one whose weights are the sum of the three colour channels.

**No weights for the in-house backbones are shipped.** The vessel-segmentation U-Net (`unet3Dds`, called `unet-vseg`) of the
FTDyn, DDoS and Beyond Nyquist papers was trained on private data and its weights exist in no repository
([DS6 data card](../data/ds6-mra.md)). Without `weights` the loss refuses to build:

```text
ValueError: unet3Dds needs `weights`: the path of its trained state dict (none is shipped)
```

For this reason the recipes use `l1` as the runnable default and mention the perceptual loss in their notes. An example with a
backbone of **random** weights, which only shows how the option is written. The numbers have
no meaning:

```yaml
model:
  loss: {type: perceptual, loss_model: unet3Dds, weights: my-vseg.pth, n_level: 3}
```

```text
unet3Dds, 3D input (1, 1, 16, 32, 32), random weights      0.0281      same image twice: 0.0
unet2D, 2D input (2, 1, 64, 64), random weights            0.0506
unet2D with resize [32, 32], mean 0.5, std 0.25            0.0940
trainable parameters in the loss                           0
```

**Offline behaviour.** `pretrained: true` is the only place where a loss uses the network, and it checks the offline switch:

```bash
export HF_HUB_OFFLINE=1
```

```text
RuntimeError: resnext1012D: `pretrained: true` downloads the ImageNet weights, but offline mode is on
```

This error appears only when the weights are not in the torch cache. The `full` container image and `patternenhancer weights
fetch` provide the two ImageNet networks; set `TORCH_HOME` to their folder ([weights](../weights.md#offline-use),
[containers](../containers.md)). Other errors:

```text
ValueError: resnext1012D needs exactly one of `weights` (...) and `pretrained: true` (...)     # both or neither
ValueError: unknown loss_model 'foo': unet3Dds, unet2D, resnext1012D or densenet161
```

A weight trained with a perceptual loss can be loaded and used for inference without the loss weights: when a weight is loaded, the
engine replaces the training loss by `l1`, because the loss network may be a file on another machine.

## Combine several losses

There is **no option that adds several registered losses with weights**: `model.loss` is one name or one dictionary. What exists:

- **Built-in mixtures** with their own weight: `restoration` (`alpha` between MS-SSIM and L1), `mixed-gradient` (`lam` for the
  gradient term), `magnitude-phase` (`weight` of the phase term), `complex-l1` (real and imaginary part, equal weights).
- **Auxiliary losses of a network**: a network that returns side outputs adds them to the main loss with its own weights, using the
  loss you chose (`unet-mss`: weights from `mss_level`; `spsr`: the Sobel map of the truth; the DDoS networks: in-plane and slice outputs).
- **A loss of your own**, which is any registered callable: write a loss that sums your terms and register it, see
  [extending](extending.md). A class with `register_loss("my-loss")` in `Engineering/losses/` is found automatically, and then
  `model.loss: {type: my-loss, ...}` works in a recipe.

```python
import torch
from patternenhancer.Engineering.losses import register_loss, build_loss

@register_loss("l1-plus-mse")
class L1PlusMSE(torch.nn.Module):
    def __init__(self, mse_weight=0.1):
        super().__init__()
        self.mse_weight = mse_weight

    def forward(self, out, target):
        return (out - target).abs().mean() + self.mse_weight * (out - target).square().mean()
```

`build_loss("l1-plus-mse")` finds it once the class has been defined in the same Python session. To use it from a recipe on the
command line, the module must be inside the package, where every command imports it ([extending](extending.md)).

## Which loss for which recipe

| Loss | Shipped recipes that use it |
| --- | --- |
| `l1` | 43 of 57: all CT recipes, the dynamic and motion recipes, and the 12 `pcct-*` recipes that inherit it from their `base` |
| `ssim` | 5: `reconresnet-2d-varden1d30`, `dualspace-resnet-paper`, and the three `reconresnet-paper-*` recipes. `unet3d-sr-cross-scale` uses `{type: ssim, dim: 3}` |
| `ssim3d-legacy` | 5: the Beyond Nyquist paper recipes |
| `complex-l1` | 3: the complex MRI recipes (`fourier-pdnet-2d-cartesian-complex` and the two thermometry recipes) |
| `mse`, `rmse`, `msssim`, `restoration`, `magnitude-phase`, `mixed-gradient`, `perceptual` | none |

## Limits

- The counts above are those of the 57 recipes at the time of writing; the [recipe list](../recipes.md) is generated from the code.
- SSIM-based losses assume data in [0, 1] (`data_range=1`). For HU data use `norm: window`, which maps the truth to [0, 1]. With HU
  data and `norm: none` they are not meaningful.
- The perceptual loss needs weights that this project does not ship for its in-house backbones. The ImageNet backbones were
  trained on photographs.
- For a loss that needs no ground truth, see [self-supervised training](self-supervised.md). That training replaces `model.loss`.
