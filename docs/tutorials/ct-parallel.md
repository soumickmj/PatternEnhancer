# CT, parallel beam, low dose

Research use only. Not a medical device.

Low-dose denoising: ReconResNet works on the filtered back-projection of all 180 views, which were measured with few photons
(`I0: 2000` per ray). Change the dose with `--model.noise.I0=...` and describe the new setting with `--recipe`. The network has a linear head and adds its
input to its output (`out_act: null, forwardV: 1`). With the sigmoid head of the MRI recipes the attenuation of the whole image would
follow the noisiest pixel of the input.

## Recipes

| Recipe | Status |
| --- | --- |
| `reconresnet-ct-parallel-lowdose` | tested |

These recipes are described in the [recipe list](../recipes.md). `tested` means that the test suite trains each of them for a few steps on phantoms and the loss falls. It does not mean that the model has been trained to a useful quality.

## Try `reconresnet-ct-parallel-lowdose` in seconds

`docs/examples/reconresnet-ct-parallel-lowdose.yaml` is this recipe with the image sizes, network widths and pattern made small, and phantoms as data. Its `recipe:` head is unchanged, so the card of the new weight names the full-size setting, not the shrunk one: throw the weight away and never put it on `PATTERNENHANCER_WEIGHTS_PATH`. It runs on a CPU. 

```bash
patternenhancer train --config docs/examples/reconresnet-ct-parallel-lowdose.yaml --output w_reconresnet-ct-parallel-lowdose
```

Output (progress bars and library warnings left out):

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
reconresnet/w_reconresnet-ct-parallel-lowdose: w_reconresnet-ct-parallel-lowdose
```

The card in `w_reconresnet-ct-parallel-lowdose/README.md` records `val_loss: 0.003`. The run took 12s including start-up. A loss after six epochs on phantoms is not a quality measure.

## Train on your data

The recipe's own data paths are placeholders (`DATA/...`). Point them at your volumes:

```bash
patternenhancer train --config reconresnet-ct-parallel-lowdose --output my-weight \
    --data.train.root=/data/train --data.val.root=/data/val
```

Any option of LightningCLI can be added, for example `--trainer.max_epochs=20`. The same command continues an interrupted run. Use `patternenhancer train --config <recipe> --output <folder> --print_config` to see every value. If you change `--model.physics` or `--model.pattern`, also give `--recipe='{"setting": {...}}'`; otherwise `train` refuses, because the weight card would describe a setting that was not trained.

To make training pairs on disk first, see `patternenhancer simulate` in the [quick start](../quickstart.md#simulate). To run on a cluster, see [`launch`](../quickstart.md#launch).
