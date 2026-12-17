# MRI, radial sampling

Research use only. Not a medical device.

Golden-angle radial spokes, gridded with a non-uniform FFT (torchkbnufft) and density compensation. The network gets the
density-compensated adjoint image. The recipe uses 60 spokes.

## Recipes

| Recipe | Status |
| --- | --- |
| `reconresnet-2d-radial` | tested |

These recipes are described in the [recipe list](../recipes.md). `tested` means that the test suite trains each of them for a few steps on phantoms and the loss falls. It does not mean that the model has been trained to a useful quality.

## Try `reconresnet-2d-radial` in seconds

`docs/examples/reconresnet-2d-radial.yaml` is this recipe with the image sizes, network widths and pattern made small, and phantoms as data. Its `recipe:` head is unchanged, so the card of the new weight names the full-size setting, not the shrunk one: throw the weight away and never put it on `PATTERNENHANCER_WEIGHTS_PATH`. It runs on a CPU. 

```bash
patternenhancer train --config docs/examples/reconresnet-2d-radial.yaml --output w_reconresnet-2d-radial
```

Output (progress bars and library warnings left out):

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
reconresnet/w_reconresnet-2d-radial: w_reconresnet-2d-radial
```

The card in `w_reconresnet-2d-radial/README.md` records `val_loss: 0.100167`. The run took 9.27s including start-up. A loss after six epochs on phantoms is not a quality measure.

## Train on your data

The recipe's own data paths are placeholders (`DATA/...`). Point them at your volumes:

```bash
patternenhancer train --config reconresnet-2d-radial --output my-weight \
    --data.train.root=/data/train --data.val.root=/data/val
```

Any option of LightningCLI can be added, for example `--trainer.max_epochs=20`. The same command continues an interrupted run. Use `patternenhancer train --config <recipe> --output <folder> --print_config` to see every value. If you change `--model.physics` or `--model.pattern`, also give `--recipe='{"setting": {...}}'`; otherwise `train` refuses, because the weight card would describe a setting that was not trained.

To make training pairs on disk first, see `patternenhancer simulate` in the [quick start](../quickstart.md#simulate). To run on a cluster, see [`launch`](../quickstart.md#launch).

Other numbers of spokes: change `--model.pattern.spokes` and describe the new setting too with `--recipe`, because the weight card
must say what the weight was trained for. The comment at the top of the recipe has the exact command. Seven published weights are
radial (four with 30 spokes, three with 60; IXI and DS6).
