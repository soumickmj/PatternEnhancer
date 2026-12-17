# CT, cone beam, sparse-view

Research use only. Not a medical device.

3D PD-UNet on whole 128^3 volumes with 360 views, every 16th kept. This recipe needs a CUDA GPU and the `cone` extra
(`pip install -e ".[cone]"`, ASTRA Toolbox, GPLv3).

## Recipes

| Recipe | Status |
| --- | --- |
| `pd-unet-ct-cone-sparse-view` | tested |

These recipes are described in the [recipe list](../recipes.md). `tested` means that the test suite trains each of them for a few steps on phantoms and the loss falls. It does not mean that the model has been trained to a useful quality.

## Try `pd-unet-ct-cone-sparse-view` in seconds

`docs/examples/pd-unet-ct-cone-sparse-view.yaml` is this recipe with the image sizes, network widths and pattern made small, and phantoms as data. Its `recipe:` head is unchanged, so the card of the new weight names the full-size setting, not the shrunk one: throw the weight away and never put it on `PATTERNENHANCER_WEIGHTS_PATH`. It needs a CUDA GPU. 

```bash
patternenhancer train --config docs/examples/pd-unet-ct-cone-sparse-view.yaml --output w_pd-unet-ct-cone-sparse-view
```

Output (progress bars and library warnings left out):

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
pd-unet/w_pd-unet-ct-cone-sparse-view: w_pd-unet-ct-cone-sparse-view
```

The card in `w_pd-unet-ct-cone-sparse-view/README.md` records `val_loss: 0.002064`. The run took 21.14s including start-up. A loss after six epochs on phantoms is not a quality measure.

## Train on your data

The recipe's own data paths are placeholders (`DATA/...`). Point them at your volumes:

```bash
patternenhancer train --config pd-unet-ct-cone-sparse-view --output my-weight \
    --data.train.root=/data/train --data.val.root=/data/val
```

Any option of LightningCLI can be added, for example `--trainer.max_epochs=20`. The same command continues an interrupted run. Use `patternenhancer train --config <recipe> --output <folder> --print_config` to see every value. If you change `--model.physics` or `--model.pattern`, also give `--recipe='{"setting": {...}}'`; otherwise `train` refuses, because the weight card would describe a setting that was not trained.

To make training pairs on disk first, see `patternenhancer simulate` in the [quick start](../quickstart.md#simulate). To run on a cluster, see [`launch`](../quickstart.md#launch).

### Adjoint mismatch

ASTRA projects along rays and back-projects per voxel, so `A_adjoint` is not the exact transpose of `A`. The measured relative
mismatch is 3e-5 for non-negative data, 5e-3 for smooth zero-mean data and 1.5 for white noise. The network does not need an
exact adjoint, but do not use this operator in conjugate-gradient or LSQR solvers. The adjointness test skips `ct-cone`. See
[limitations](../limitations.md#cone-beam-adjoint-mismatch).

### Size

The example below uses a tiny geometry. The full recipe was not run at 128^3 with `fine: 2`; its note says so.
