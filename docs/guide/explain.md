# Explain

`patternenhancer explain` makes an attribution map for one slice: for every pixel of the input image it says how much that pixel
changed a number that you choose, the mean output of the network in a region (or the mean error in that region). It uses
[Captum](https://captum.ai) and works on networks that take an image as input. Use it to see which parts of the input a
reconstruction network relies on for a region of the output. It does not tell you whether the output is right. Research use only.

```bash
pip install 'patternenhancer[xai]'      # Captum is an extra
patternenhancer explain --weight my-weight --input x0_mag.nii.gz --slice 4 \
    --method saliency --target 8 24 8 24 --output attr_sal.nii.gz --png attr_sal.png
```

```text
attr_sal.nii.gz
attr_sal.png
```

`x0_mag.nii.gz` is the magnitude of the zero-filled image of the simulated phantom (12 slices of 32 x 32) and `my-weight` is a
phantom weight (see [infer](infer.md#a-small-weight-for-the-examples)). `attr_sal.nii.gz` has the shape of the input volume. Slice 4 holds the map, all other slices are zero. `attr_sal.png` shows the same map with grey (128) for no
attribution, white for the largest positive value and black for the largest negative value of the map.

## What is explained

The command explains one number, `f`, which depends on the input image `x`:

- by default, `f` is the **mean of the network output** over a rectangle (`--target`, default the whole slice);
- with `--reference image.nii.gz`, `f` is the **mean absolute error** between the output and the same slice of the reference, over
  that rectangle.

The map has the shape of the input. A positive value at a pixel means that more signal there increases `f` (more output in the
region, or more error), a negative value that it decreases `f`. The sign is with respect to the method's baseline (below).

The network gets the slice as its initial image `x0`, scaled by the **maximum of this slice** (not of the volume, as `infer` does for 2D
weights). Data consistency is not part of `f`. The operator of the weight is not used: the image goes straight into the network.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--weight` | required | A weight id or a weight folder. Must be an image-space network. |
| `--input` | required | A volume file that holds the image the network takes as input. See "Input" below. |
| `--slice N` | required | Index along the first axis of the volume as the reader returns it (the slice axis; for NIfTI the third axis of the file). Out of range gives `IndexError`. |
| `--method` | `integrated-gradients` | `integrated-gradients`, `saliency` or `occlusion`. |
| `--target TOP BOTTOM LEFT RIGHT` | whole slice | Rows `TOP:BOTTOM` and columns `LEFT:RIGHT` of the slice, in array indices. `BOTTOM` and `RIGHT` are not included. |
| `--reference FILE` | none | Explain the error against this image. Same grid as `--input`; the same slice number is used. |
| `--output` | required | The map. NIfTI, or the format of the input. It must not exist: `FileExistsError` otherwise. |
| `--png` | none | Also write a PNG of the map. An existing PNG is overwritten without a message. |
| `--window N` | `8` | `occlusion` only: the side of the square window, in pixels. The stride is half of it. |
| `--steps N` | `16` | `integrated-gradients` only: the number of interpolation steps. |
| `--device` | GPU if there is one | A torch device. |

## Methods

| Method | Computes | Cost (forward and backward passes of one slice) | Baseline |
| --- | --- | --- | --- |
| `saliency` | The gradient of `f` with respect to each pixel, with its sign (`abs=False`). | 1 | none (local) |
| `integrated-gradients` | The path integral of the gradient from a black image (all zeros) to the input, in `--steps` steps. | `--steps` | zeros |
| `occlusion` | The change of `f` when a `--window` x `--window` square is set to 0, slid over the image with stride `window // 2` (at least 1). | about `((H - w) / s + 1) * ((W - w) / s + 1)` forward passes | zeros |

On the phantom weight and slice 4, for a 16 x 16 target `8 24 8 24`: the saliency map ranged from -0.0099 to 0.0125, the occlusion map
(`--window 8`) from -0.017 to 0.049. The units are those of `f` (the image unit of the network input after scaling), and the
methods have different meanings, so the numbers are not comparable between methods.

Several maps from one run:

```bash
patternenhancer explain --weight my-weight --input x0_mag.nii.gz --slice 4 --output attr_ig.nii.gz --png attr_ig.png
patternenhancer explain --weight my-weight --input x0_mag.nii.gz --slice 4 --method occlusion --window 8 \
    --target 8 24 8 24 --output attr_occ.nii.gz --png attr_occ.png
patternenhancer explain --weight my-weight --input x0_mag.nii.gz --slice 4 --reference small.nii.gz \
    --target 8 24 8 24 --output attr_err.nii.gz
```

```text
attr_ig.nii.gz
attr_ig.png
attr_occ.nii.gz
attr_occ.png
attr_err.nii.gz
```

(With `--reference small.nii.gz` the map is that of the mean absolute error against the fully sampled phantom.)

## Input

`--input` must hold the **image that goes into the network**: a zero-filled image, an interpolated low-resolution image, a noisy
image, in a format that `io.read` gives as a real 3D array `(slices, H, W)` (NIfTI, NPY, MAT, DICOM). Three cases to know:

- **A fully sampled image is not the input of a reconstruction network.** `small.nii.gz` (the phantom itself) runs, but it is not
  what the weight saw in training. Make the zero-filled image, for example from the simulated file:
  `np.abs(h5["x0"][:, 0])` saved as NIfTI (that is what `x0_mag.nii.gz` is above).
- **An HDF5 sample of `simulate` is refused**, because the file holds several images. Save its `x0` as above.
- **A DICOM series works, and writes a DICOM series.** `--output` is then a new folder with a derived series that has all patient
  data of the input in its header. `explain` has no `--deidentify` option. Treat the output as personal data
  ([patient data](../patient-data.md)), or convert the input to NIfTI first.

## Which networks work

| Network | Result |
| --- | --- |
| Image-space 2D networks (`reconresnet`, ...), also when the weight was trained with an operator | Works. The operator is not used by `explain`. |
| Networks that need the measurements (`pd-net`, `pd-unet`, `fourier-pdnet`, `fourier-pdunet`, ...) | Refused: `explain is for networks that see only an image, not the measurements`. |
| 3D networks (`unet3d`, ...) | Refused: `explain` works on single slices. |
| Networks with a second input (a prior) | Not supported: they expect more than one input channel, and `explain` gives one. |
| Complex-valued networks | Not tested; `explain` gives a real input. |

## How to read a map

1. **Start from the region.** A map explains the number you chose. Choose `--target` small enough to mean something (a lesion,
   one organ) and look at where the attribution is concentrated. A map for the whole slice shows mostly the large structures.
2. **Compare methods.** `saliency` is local (what a tiny change does). `occlusion` is what happens when a block of the image is removed
   (a large change, not a tiny one). If the three methods disagree, the story is not robust. They are allowed to disagree:
   they answer different questions.
3. **Look at the sign.** With `--reference`, a positive pixel increases the error in the region, a negative one decreases it.
4. **Know the baseline.** `integrated-gradients` and `occlusion` compare with an all-zero image. For an MR image, zero is
   background; for a CT image in HU, zero is water, not air.
5. **Check completeness for integrated gradients.** In theory the pixels of the map add up to `f(x) - f(baseline)`. Check
   `attr.sum()` against the difference of two forward passes before you trust the picture.

!!! warning
    On the phantom weight of this page, integrated gradients did **not** meet that completeness check. For slice 4 of the clean phantom (`small.nii.gz` as input) the true
    difference `f(x) - f(0)` is -0.0245. The sum of the map was -0.00016 with 16 steps (the default), -0.00062 with 64,
    -0.00266 with 256 and -0.00342 with 1024. The network uses instance normalisation, which makes its output almost independent of
    the scale of the input: `f(a x)` was 0.5247 for `a` = 0.001 and 0.5246 for `a` = 1, but 0.549 for `a` = 0 (the baseline). The path from the
    baseline to the image has all its change in a very small neighbourhood of zero, which a few steps cannot resolve. If your weight
    has the same kind of normalisation, the map of integrated gradients depends on `--steps` and does not show the full effect.
    Prefer `saliency` and `occlusion` for such weights, and always compare more than one method.

## Limits

- **An attribution map is not an explanation of correctness.** It shows where the network looked, not where it was right. A
  high-attribution region can be one where the output is wrong.
- **One slice at a time.** The output volume has zeros in all other slices.
- **The result depends on the scalar, the baseline and the method.** There is no single correct map.
- **Image-space, real, 2D networks only** (table above).
- **No uncertainty.** The map is deterministic. For a measure of stability of the output use [uncertainty](uncertainty.md).
- **Slow for large images with `occlusion`.** A 256 x 256 slice with `--window 8` needs about 4000 forward passes (stride 4).
  `integrated-gradients` needs `--steps` forward and backward passes.
- **Orientation of the PNG** is that of the array: row 0 on top, as stored. It is not reoriented to the scanner.
- **Not a clinical tool.** Do not use maps to support a diagnosis.

## Errors you may meet

| Message | Action |
| --- | --- |
| `explain needs captum: pip install 'patternenhancer[xai]'` | Install the extra. |
| `explain is for networks that see only an image, not the measurements` | Use an image-space weight. |
| `FileExistsError: attr.nii.gz` | Choose a new `--output`. |
| `IndexError: index 40 is out of bounds for dimension 0 with size 12` | `--slice` is larger than the number of slices. |
| `... is a sample of simulate` | Save the zero-filled image (`x0`) as NIfTI. |
| `... is a 3d network` | Not supported. Use a weight for 2D images. |
| A shape error with `expected input[...] to have N channels` | The network takes a prior as well. Not supported. |
