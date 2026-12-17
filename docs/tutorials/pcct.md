# Photon-counting CT, 3D super-resolution

Research use only. Not a medical device.

The aim is to make a thick-slice or conventional CT series look like a thin, sharp photon-counting CT (PCCT) series, in image
space and in HU. The work is planned for a clinical study. Patient data are described in [patient-data.md](../patient-data.md). **No result on real
PCCT data exists yet.**

## Recipes

All `pcct-*` recipes share the data, HU window, loss and training budget of `pcct-unet3d` (they name it as `base`) and change the
model only, so that a comparison between models is fair.

| Recipe | Model | Status |
| --- | --- | --- |
| `pcct-unet3d` | 3D U-Net | tested |
| `pcct-unet-mss` | 3D U-Net with multi-scale supervision | tested |
| `pcct-rrdb` | RRDB | tested |
| `pcct-shuffleunet` | ShuffleUNet | tested |
| `pcct-reconresnet` | 3D ReconResNet | tested |
| `pcct-reconresnet-slicewise` | 2D ReconResNet, slice by slice | tested |
| `pcct-pd-net`, `pcct-pd-unet` | Primal-dual networks on the image-space operator | tested |
| `pcct-fourier-pdnet`, `pcct-fourier-pdunet` | Fourier primal-dual networks | tested |
| `pcct-interpolation`, `pcct-drunet-pnp`, `pcct-ram` | Zero-shot baselines (interpolation, plug-and-play DRUNet, RAM) | experimental, not supported |

The data and the degradation in the recipes are placeholders until the site's series and a calibration exist.

A 2D recipe outside this comparison, `reconresnet-ct-mtf-blur`, undoes a lower in-plane MTF only, for example of a soft reconstruction
kernel, at unchanged pixels and slices. Its blur and noise are placeholders too. Its shrunk example gave `val_loss: 0.064544`:

```bash
patternenhancer train --config docs/examples/reconresnet-ct-mtf-blur.yaml --output w_reconresnet-ct-mtf-blur
```

## Steps

The commands, in the order of the operating guide. Steps 1 to 3, the interpolation baseline of step 4, and steps 6 and 7 were run on phantoms and synthetic DICOM series (phantoms
written as CT series with made-up patient names); the output is below and in the [quick start](../quickstart.md#cohort). The numbers
describe synthetic data and an untrained network: they show that the chain runs.

1. `patternenhancer cohort audit --root <dicom tree> --output audit --links` writes one row per series with pseudonyms, and a folder of
   links to the usable series.
2. `patternenhancer cohort split --csv cohort.csv --holdout-scanner <scanner> --output cohort` makes patient-level splits with one scanner
   held out.
3. `patternenhancer pcct calibrate --high <thin series> --low <thick series> --noise-roi ... --output degradation.yaml` fits the slice
   profile, blur and noise. Check `rms_hu` against the noise of the thick series before using the block.
4. Stage A, zero-shot: `patternenhancer pcct zero-shot --data '<glob>' --cohort cohort --degradation degradation.yaml --output stageA`.
   The interpolation baseline needs no download; `pcct-drunet-pnp` and `pcct-ram` fetch pretrained models (not run here).
5. Stage B, pretrained and adapted: `patternenhancer pcct adapt ... --method norm lora dora full --output stageB` (not run here: it needs
   the parent weights of the recipes).
6. Stage C, from scratch: `patternenhancer pcct scratch ... --output stageC`.
7. `patternenhancer pcct test --weights <reference> <others> --data ... --cohort cohort --split heldout --output report` compares the
   weights on simulated scans of held-back patients, by subgroup, with paired tests across patients.

Run with the phantom defaults of the recipes (placeholders, no `--data`):

```bash
patternenhancer pcct zero-shot --models pcct-interpolation --output zs
patternenhancer pcct scratch --models pcct-rrdb --output sc --trainer.max_epochs=1 --trainer.limit_train_batches=2 --trainer.limit_val_batches=1
```

```text
interpolation/pcct-interpolation-linear: zs/pcct-interpolation-linear
interpolation/pcct-interpolation-cubic: zs/pcct-interpolation-cubic
interpolation/pcct-interpolation-lanczos: zs/pcct-interpolation-lanczos
interpolation/pcct-interpolation-sinc: zs/pcct-interpolation-sinc
...
rrdb/pcct-rrdb: sc/pcct-rrdb
```

The second command took 26 seconds on one V100. Then `test` on 12 synthetic series of 12 patients (scanner `B` held out; split 50 %, 25 %,
25 %), comparing the linear interpolation with that barely trained RRDB on the test split:

```bash
patternenhancer pcct test --weights zs/pcct-interpolation-linear sc/pcct-rrdb --data 'aud2/series/*' --cohort coh2 --split test --output rep2
```

```text
no paired tests: fewer than 6 patients
metric                                        bias     nrmse       psnr        rmse      ssim
weight
interpolation/pcct-interpolation-linear   0.000044  0.027236  31.297055  111.532422  0.762992
rrdb/pcct-rrdb                           83.081482  0.098308  20.148232  402.570822  0.210049
```

The folder `rep2` has `per_series.csv`, `summary.csv`, `cost.csv` and `settings.json`. Paired tests need at least six patients in
the split. As expected, the barely trained network is worse than interpolation. The `scratch` run also printed an
`OSError: Device or resource busy` about a temporary folder when it exited (multiprocessing clean-up on this shared file
system); the weight was written.

## What to keep in mind

- Everything is in HU, with one wide window for every anatomy.
- A network can invent or remove small structures such as fine implants. The primary metric planned is a reader-task measure
  agreed with the clinicians, not SSIM.
- Patient data stay on site. Weights trained on them stay on site until written approval. See the
  [patient data note](../patient-data.md).
