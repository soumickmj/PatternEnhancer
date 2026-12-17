# Dynamic MRI super-resolution (3D+t)

Research use only. Not a medical device.

DDoS-UNet (Chatterjee et al., IEEE Access 2024, [10.1109/ACCESS.2024.3427674](https://doi.org/10.1109/ACCESS.2024.3427674))
super-resolves one time point with the previous one as a prior. The recipe makes the dynamics from static volumes by random
elastic deformation, because large dynamic training sets are not public. Real dynamic series on disk need the dataset type `dynamic`
with `root`, `static` and no `synthetic`; see `Engineering/datasets/dynamic.py`.

## Recipes

| Recipe | Status |
| --- | --- |
| `ddos-unet-dynamic-sr` | tested |

These recipes are described in the [recipe list](../recipes.md). `tested` means that the test suite trains each of them for a few steps on phantoms and the loss falls. It does not mean that the model has been trained to a useful quality.

## Try `ddos-unet-dynamic-sr` in seconds

`docs/examples/ddos-unet-dynamic-sr.yaml` is this recipe with the image sizes, network widths and pattern made small, and phantoms as data. Its `recipe:` head is unchanged, so the card of the new weight names the full-size setting, not the shrunk one: throw the weight away and never put it on `PATTERNENHANCER_WEIGHTS_PATH`. It runs on a CPU. 

```bash
patternenhancer train --config docs/examples/ddos-unet-dynamic-sr.yaml --output w_ddos-unet-dynamic-sr
```

Output (progress bars and library warnings left out):

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
ddos-unet/w_ddos-unet-dynamic-sr: w_ddos-unet-dynamic-sr
```

The card in `w_ddos-unet-dynamic-sr/README.md` records `val_loss: 0.110157`. The run took 9.40s including start-up. A loss after six epochs on phantoms is not a quality measure.

## Train on your data

The recipe's own data paths are placeholders (`DATA/...`). Point them at your volumes:

```bash
patternenhancer train --config ddos-unet-dynamic-sr --output my-weight \
    --data.train.root=/data/train --data.val.root=/data/val
```

Any option of LightningCLI can be added, for example `--trainer.max_epochs=20`. The same command continues an interrupted run. Use `patternenhancer train --config <recipe> --output <folder> --print_config` to see every value. If you change `--model.physics` or `--model.pattern`, also give `--recipe='{"setting": {...}}'`; otherwise `train` refuses, because the weight card would describe a setting that was not trained.

To make training pairs on disk first, see `patternenhancer simulate` in the [quick start](../quickstart.md#simulate). To run on a cluster, see [`launch`](../quickstart.md#launch).

### Data for the example

The recipe reads volumes from a folder. The shrunk example expects `volumes/` with two small NIfTI files:

```bash
python - <<'EOF'
import nibabel as nib, numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter
Path("volumes").mkdir(exist_ok=True)
for i in range(2):
    b = gaussian_filter(np.random.default_rng(i).random((16, 16, 8), dtype=np.float32), 2)
    nib.save(nib.Nifti1Image(b / b.max() * 0.9 + 0.1, np.eye(4)), f"volumes/v{i}.nii.gz")
EOF
```
