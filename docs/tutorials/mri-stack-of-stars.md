# MRI, stack-of-stars 3D

Research use only. Not a medical device.

Radial in plane, Cartesian along the slices. A 3D ReconResNet works on patches of the gridded adjoint. The patch size must equal
`physics.img_size` (depth first).

## Recipes

| Recipe | Status |
| --- | --- |
| `reconresnet-3d-stack-of-stars` | tested |

These recipes are described in the [recipe list](../recipes.md). `tested` means that the test suite trains each of them for a few steps on phantoms and the loss falls. It does not mean that the model has been trained to a useful quality.

## Try `reconresnet-3d-stack-of-stars` in seconds

`docs/examples/reconresnet-3d-stack-of-stars.yaml` is this recipe with the image sizes, network widths and pattern made small, and phantoms as data. Its `recipe:` head is unchanged, so the card of the new weight names the full-size setting, not the shrunk one: throw the weight away and never put it on `PATTERNENHANCER_WEIGHTS_PATH`. It runs on a CPU. 

```bash
patternenhancer train --config docs/examples/reconresnet-3d-stack-of-stars.yaml --output w_reconresnet-3d-stack-of-stars
```

Output (progress bars and library warnings left out):

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
reconresnet/w_reconresnet-3d-stack-of-stars: w_reconresnet-3d-stack-of-stars
```

The card in `w_reconresnet-3d-stack-of-stars/README.md` records `val_loss: 0.075403`. The run took 9.32s including start-up. A loss after six epochs on phantoms is not a quality measure.

## Train on your data

The recipe's own data paths are placeholders (`DATA/...`). Point them at your volumes:

```bash
patternenhancer train --config reconresnet-3d-stack-of-stars --output my-weight \
    --data.train.root=/data/train --data.val.root=/data/val
```

Any option of LightningCLI can be added, for example `--trainer.max_epochs=20`. The same command continues an interrupted run. Use `patternenhancer train --config <recipe> --output <folder> --print_config` to see every value. If you change `--model.physics` or `--model.pattern`, also give `--recipe='{"setting": {...}}'`; otherwise `train` refuses, because the weight card would describe a setting that was not trained.

To make training pairs on disk first, see `patternenhancer simulate` in the [quick start](../quickstart.md#simulate). To run on a cluster, see [`launch`](../quickstart.md#launch).
