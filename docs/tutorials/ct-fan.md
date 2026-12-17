# CT, fan beam: sparse-view, limited-angle, limited-view, truncated

Research use only. Not a medical device.

PD-UNet (Ernst et al., Neural Networks 2023, [10.1016/j.neunet.2023.08.004](https://doi.org/10.1016/j.neunet.2023.08.004))
reconstructs from a sinogram with a subset of the views. Training data are simulated from a twice finer grid with transmission
noise, so the inverse crime is avoided (see [limitations](../limitations.md#inverse-crime-in-legacy-recipes)). The paper recipes
(`pd-unet-ct-fan-paper`, `pd-net-ct-fan-paper`) are `reproduces-paper`, not `tested`, and use the noise-free legacy simulation.

## Recipes

| Recipe | Status |
| --- | --- |
| `pd-unet-ct-fan-sparse-view` | tested |
| `pd-unet-ct-fan-limited-angle` | tested |
| `pd-unet-ct-fan-limited-view` | tested |
| `pd-unet-ct-fan-truncated` | tested |

These recipes are described in the [recipe list](../recipes.md). `tested` means that the test suite trains each of them for a few steps on phantoms and the loss falls. It does not mean that the model has been trained to a useful quality.

## Try `pd-unet-ct-fan-sparse-view` in seconds

`docs/examples/pd-unet-ct-fan-sparse-view.yaml` is this recipe with the image sizes, network widths and pattern made small, and phantoms as data. Its `recipe:` head is unchanged, so the card of the new weight names the full-size setting, not the shrunk one: throw the weight away and never put it on `PATTERNENHANCER_WEIGHTS_PATH`. It runs on a CPU. 

```bash
patternenhancer train --config docs/examples/pd-unet-ct-fan-sparse-view.yaml --output w_pd-unet-ct-fan-sparse-view
```

Output (progress bars and library warnings left out):

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
pd-unet/w_pd-unet-ct-fan-sparse-view: w_pd-unet-ct-fan-sparse-view
```

The card in `w_pd-unet-ct-fan-sparse-view/README.md` records `val_loss: 0.00275`. The run took 19.76s including start-up. A loss after six epochs on phantoms is not a quality measure.

## Try `pd-unet-ct-fan-limited-angle` in seconds

`docs/examples/pd-unet-ct-fan-limited-angle.yaml` is this recipe with the image sizes, network widths and pattern made small, and phantoms as data. Its `recipe:` head is unchanged, so the card of the new weight names the full-size setting, not the shrunk one: throw the weight away and never put it on `PATTERNENHANCER_WEIGHTS_PATH`. It runs on a CPU. 

```bash
patternenhancer train --config docs/examples/pd-unet-ct-fan-limited-angle.yaml --output w_pd-unet-ct-fan-limited-angle
```

Output (progress bars and library warnings left out):

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
pd-unet/w_pd-unet-ct-fan-limited-angle: w_pd-unet-ct-fan-limited-angle
```

The card in `w_pd-unet-ct-fan-limited-angle/README.md` records `val_loss: 0.002348`. The run took 20.65s including start-up. A loss after six epochs on phantoms is not a quality measure.

## Train on your data

The recipe's own data paths are placeholders (`DATA/...`). Point them at your volumes:

```bash
patternenhancer train --config pd-unet-ct-fan-sparse-view --output my-weight \
    --data.train.root=/data/train --data.val.root=/data/val
```

Any option of LightningCLI can be added, for example `--trainer.max_epochs=20`. The same command continues an interrupted run. Use `patternenhancer train --config <recipe> --output <folder> --print_config` to see every value. If you change `--model.physics` or `--model.pattern`, also give `--recipe='{"setting": {...}}'`; otherwise `train` refuses, because the weight card would describe a setting that was not trained.

To make training pairs on disk first, see `patternenhancer simulate` in the [quick start](../quickstart.md#simulate). To run on a cluster, see [`launch`](../quickstart.md#launch).

### Limited view and truncated detector

`pd-unet-ct-fan-limited-view` measures 45 random views of the 360, another set for every slice and epoch. `pd-unet-ct-fan-truncated`
uses the 300 central detector pixels of 511, which see a circle of 218 mm of the 256 mm image. The first reconstruction of truncated
data has a bright rim at that circle, and what the network draws outside of it is a guess. Both have a shrunk example; on a CPU they
gave `val_loss: 0.004166` and `0.005904`:

```bash
patternenhancer train --config docs/examples/pd-unet-ct-fan-limited-view.yaml --output w_pd-unet-ct-fan-limited-view
patternenhancer train --config docs/examples/pd-unet-ct-fan-truncated.yaml --output w_pd-unet-ct-fan-truncated
```

### Geometry

The geometry (source and detector distances, pixel and detector spacing) is in `Cargo/geometries/pd-unet-fan.yaml`. Volumes
are read in HU and converted to attenuation by the dataset (`units: mu`). Check that your data are in HU before training. The slices
are resized to 256 x 256 (`size: 256`) and projected with the pixel size of the geometry, 1 mm, whatever their own is. See the
[limitations](../limitations.md#ct-pixel-size) for what that changes.

### Sparsity

The sparse-view recipe keeps every 8th of 360 views. For every 4th or every 16th, change `--model.pattern.every` and give the
new setting with `--recipe='{"setting": {...}}'`; the exact line is in the comment at the top of the recipe.

### Weights

There is no published weight for CT. `patternenhancer list --modality ct --sampling fan` lists only MRI weights as "fine-tunable", at
distance 19: they share nothing with a CT task but the architecture family, so train from the recipe instead.
