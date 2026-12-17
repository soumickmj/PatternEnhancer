# MRI super-resolution (3D, static)

Research use only. Not a medical device.

A 3D U-Net takes a low-resolution volume and returns a high-resolution one. Three degradations are `tested`:
anti-aliased resampling (`sr-image`), truncation of k-space (`sr-kspace`) and one network for several factors, 2 to 4 per axis
(`unet3d-sr-cross-scale`, from Beyond Nyquist, Chatterjee et al., Journal of Imaging 2024,
[10.3390/jimaging10090207](https://doi.org/10.3390/jimaging10090207)).

## Recipes

| Recipe | Status |
| --- | --- |
| `unet3d-sr-image-3d` | tested |
| `unet3d-sr-kspace-3d` | tested |
| `unet3d-sr-cross-scale` | tested |

These recipes are described in the [recipe list](../recipes.md). `tested` means that the test suite trains each of them for a few steps on phantoms and the loss falls. It does not mean that the model has been trained to a useful quality.

## Try `unet3d-sr-image-3d` in seconds

`docs/examples/unet3d-sr-image-3d.yaml` is this recipe with the image sizes, network widths and pattern made small, and phantoms as data. Its `recipe:` head is unchanged, so the card of the new weight names the full-size setting, not the shrunk one: throw the weight away and never put it on `PATTERNENHANCER_WEIGHTS_PATH`. It runs on a CPU. 

```bash
patternenhancer train --config docs/examples/unet3d-sr-image-3d.yaml --output w_unet3d-sr-image-3d
```

Output (progress bars and library warnings left out):

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
unet3d/w_unet3d-sr-image-3d: w_unet3d-sr-image-3d
```

The card in `w_unet3d-sr-image-3d/README.md` records `val_loss: 0.084515`. The run took 9.08s including start-up. A loss after six epochs on phantoms is not a quality measure.

## Try `unet3d-sr-kspace-3d` in seconds

`docs/examples/unet3d-sr-kspace-3d.yaml` is this recipe with the image sizes, network widths and pattern made small, and phantoms as data. Its `recipe:` head is unchanged, so the card of the new weight names the full-size setting, not the shrunk one: throw the weight away and never put it on `PATTERNENHANCER_WEIGHTS_PATH`. It runs on a CPU. 

```bash
patternenhancer train --config docs/examples/unet3d-sr-kspace-3d.yaml --output w_unet3d-sr-kspace-3d
```

Output (progress bars and library warnings left out):

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
unet3d/w_unet3d-sr-kspace-3d: w_unet3d-sr-kspace-3d
```

The card in `w_unet3d-sr-kspace-3d/README.md` records `val_loss: 0.076912`. The run took 8.94s including start-up. A loss after six epochs on phantoms is not a quality measure.

## Try `unet3d-sr-cross-scale` in seconds

`docs/examples/unet3d-sr-cross-scale.yaml` is this recipe with the image sizes, network widths and pattern made small, and phantoms as data. Its `recipe:` head is unchanged, so the card of the new weight names the full-size setting, not the shrunk one: throw the weight away and never put it on `PATTERNENHANCER_WEIGHTS_PATH`. It runs on a CPU. 

```bash
patternenhancer train --config docs/examples/unet3d-sr-cross-scale.yaml --output w_unet3d-sr-cross-scale
```

Output (progress bars and library warnings left out):

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
unet3d/w_unet3d-sr-cross-scale: w_unet3d-sr-cross-scale
```

The card in `w_unet3d-sr-cross-scale/README.md` records `val_loss: 0.060437`. The run took 9.01s including start-up. A loss after six epochs on phantoms is not a quality measure.

## Train on your data

The recipe's own data paths are placeholders (`DATA/...`). Point them at your volumes:

```bash
patternenhancer train --config unet3d-sr-image-3d --output my-weight \
    --data.train.root=/data/train --data.val.root=/data/val
```

Any option of LightningCLI can be added, for example `--trainer.max_epochs=20`. The same command continues an interrupted run. Use `patternenhancer train --config <recipe> --output <folder> --print_config` to see every value. If you change `--model.physics` or `--model.pattern`, also give `--recipe='{"setting": {...}}'`; otherwise `train` refuses, because the weight card would describe a setting that was not trained.

To make training pairs on disk first, see `patternenhancer simulate` in the [quick start](../quickstart.md#simulate). To run on a cluster, see [`launch`](../quickstart.md#launch).

### Published weight

`unet3d/mri-sr-3d-centre6p25-chaos` is a 3D U-Net trained on CHAOS with 6.25 % of k-space (the centre) kept. Its training data are
under a non-commercial licence: read the [CHAOS data card](../data/chaos.md) first.

```bash
patternenhancer list --modality mri --task sr --dim 3d
patternenhancer infer --weight unet3d/mri-sr-3d-centre6p25-chaos --input lr16.nii.gz --output sr_pub.nii.gz
```

The input to the second command was a 16 x 16 x 16 random smooth volume, to check that the weight loads and runs. The command
printed `sr_pub.nii.gz` and wrote `sr_pub.nii.gz.json`, which names the weight, its SHA-256 and its trained setting (`kspace-truncation`,
fraction 0.0625, abdomen). Add `--patch D H W` to run big volumes in blended patches, and `--size D H W` to interpolate a low-resolution input
to the grid the weight refines.
