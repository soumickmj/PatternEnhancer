# MRI, Cartesian sampling

Research use only. Not a medical device.

Fully sampled Cartesian k-space is undersampled along the phase-encoding direction. This is the setting of the ReconResNet paper
(Chatterjee et al., Computers in Biology and Medicine 2022, [10.1016/j.compbiomed.2022.105321](https://doi.org/10.1016/j.compbiomed.2022.105321)).
Six recipes are `tested`: `reconresnet-2d-varden1d30` (real images, 1D variable density, 30 % of k-space),
`fourier-pdnet-2d-cartesian-complex` (complex images, dual domain), `reconresnet-2d-cartesian-multicoil` (eight simulated coils),
`reconresnet-2d-fastmri-multicoil` (raw multi-coil data in the fastMRI layout, coil maps from ESPIRiT),
`reconresnet-3d-cartesian-poisson` (3D, Poisson-disc mask) and `reconresnet-2d-mri-denoise` (fully sampled, noise only).

## Recipes

| Recipe | Status |
| --- | --- |
| `reconresnet-2d-varden1d30` | tested |
| `fourier-pdnet-2d-cartesian-complex` | tested |
| `reconresnet-2d-cartesian-multicoil` | tested |
| `reconresnet-2d-fastmri-multicoil` | tested |
| `reconresnet-3d-cartesian-poisson` | tested |
| `reconresnet-2d-mri-denoise` | tested |

These recipes are described in the [recipe list](../recipes.md). `tested` means that the test suite trains each of them for a few steps on phantoms and the loss falls. It does not mean that the model has been trained to a useful quality.

## Try `reconresnet-2d-varden1d30` in seconds

`docs/examples/reconresnet-2d-varden1d30.yaml` is this recipe with the image sizes, network widths and pattern made small, and phantoms as data. Its `recipe:` head is unchanged, so the card of the new weight names the full-size setting, not the shrunk one: throw the weight away and never put it on `PATTERNENHANCER_WEIGHTS_PATH`. It runs on a CPU. 

```bash
patternenhancer train --config docs/examples/reconresnet-2d-varden1d30.yaml --output w_reconresnet-2d-varden1d30
```

Output (progress bars and library warnings left out):

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
reconresnet/w_reconresnet-2d-varden1d30: w_reconresnet-2d-varden1d30
```

The card in `w_reconresnet-2d-varden1d30/README.md` records `val_loss: 0.474008`. The run took 8.68s including start-up. A loss after six epochs on phantoms is not a quality measure.

## Try `fourier-pdnet-2d-cartesian-complex` in seconds

`docs/examples/fourier-pdnet-2d-cartesian-complex.yaml` is this recipe with the image sizes, network widths and pattern made small, and phantoms as data. Its `recipe:` head is unchanged, so the card of the new weight names the full-size setting, not the shrunk one: throw the weight away and never put it on `PATTERNENHANCER_WEIGHTS_PATH`. It runs on a CPU. 

```bash
patternenhancer train --config docs/examples/fourier-pdnet-2d-cartesian-complex.yaml --output w_fourier-pdnet-2d-cartesian-complex
```

Output (progress bars and library warnings left out):

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
fourier-pdnet/w_fourier-pdnet-2d-cartesian-complex: w_fourier-pdnet-2d-cartesian-complex
```

The card in `w_fourier-pdnet-2d-cartesian-complex/README.md` records `val_loss: 0.130423`. The run took 9.13s including start-up. A loss after six epochs on phantoms is not a quality measure.

## Try `reconresnet-2d-cartesian-multicoil` in seconds

`docs/examples/reconresnet-2d-cartesian-multicoil.yaml` is this recipe with the image sizes, network widths and pattern made small, and phantoms as data. Its `recipe:` head is unchanged, so the card of the new weight names the full-size setting, not the shrunk one: throw the weight away and never put it on `PATTERNENHANCER_WEIGHTS_PATH`. It runs on a CPU. 

```bash
patternenhancer train --config docs/examples/reconresnet-2d-cartesian-multicoil.yaml --output w_reconresnet-2d-cartesian-multicoil
```

Output (progress bars and library warnings left out):

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
reconresnet/w_reconresnet-2d-cartesian-multicoil: w_reconresnet-2d-cartesian-multicoil
```

The card in `w_reconresnet-2d-cartesian-multicoil/README.md` records `val_loss: 0.118759`. The run took 8.63s including start-up. A loss after six epochs on phantoms is not a quality measure.

## Try `reconresnet-2d-fastmri-multicoil` in seconds

This recipe reads raw data. The shrunk example expects a folder `fastmri/` with one small file in the fastMRI layout, made here from
phantoms and simulated coils:

```bash
python - <<'EOF'
import h5py, torch
from pathlib import Path
from patternenhancer.Engineering.datasets.phantom import Phantom
from patternenhancer.Engineering.physics.fft import fftc
from patternenhancer.Engineering.physics.multicoil import simulate_coil_maps
data = Phantom((32, 32), 4)
x = torch.nn.functional.pad(torch.stack([data[i]["x"] for i in range(4)]), (0, 0, 16, 16))  # the readout is oversampled twice
Path("fastmri").mkdir()
with h5py.File("fastmri/scan.h5", "w") as f:
    f["kspace"] = fftc(simulate_coil_maps([64, 32], 3, seed=0) * x).numpy()
    f["reconstruction_rss"] = x[:, 0, 16:48].numpy()
EOF
patternenhancer train --config docs/examples/reconresnet-2d-fastmri-multicoil.yaml --output w_reconresnet-2d-fastmri-multicoil
```

```text
`Trainer.fit` stopped: `max_epochs=6` reached.
reconresnet/w_reconresnet-2d-fastmri-multicoil: w_reconresnet-2d-fastmri-multicoil
```

The card records `val_loss: 0.102831`. Nobody has run this recipe on real fastMRI data yet. On files of the real size the first epoch is
slow, because ESPIRiT takes about 10 s per slice with 15 coils on a CPU.

## 3D Poisson-disc sampling, and denoising

`reconresnet-3d-cartesian-poisson` reads out along the first axis and samples a quarter of the two phase-encode axes with a
variable-density Poisson disc. Drawing such a mask takes about 0.3 s, so the pattern keeps 256 fixed masks (`pool: 256`).
`reconresnet-2d-mri-denoise` has no undersampling: complex noise is added to the image with a synthetic phase, and the network sees the
magnitude, so the noise is Rician. The shrunk examples gave `val_loss: 0.067786` and `0.106135`:

```bash
patternenhancer train --config docs/examples/reconresnet-3d-cartesian-poisson.yaml --output w_reconresnet-3d-cartesian-poisson
patternenhancer train --config docs/examples/reconresnet-2d-mri-denoise.yaml --output w_reconresnet-2d-mri-denoise
```

## Train on your data

The recipe trains on phantoms. Replace them with your volumes (NIfTI, DICOM series or similar; `crop` is the slice size):

```bash
patternenhancer train --config reconresnet-2d-varden1d30 --output my-weight \
    --data.train='{type: slices, root: /data/train, crop: 256}' \
    --data.val='{type: slices, root: /data/val, crop: 256}'
```

Any option of LightningCLI can be added, for example `--trainer.max_epochs=20`. The same command continues an interrupted run. Use `patternenhancer train --config <recipe> --output <folder> --print_config` to see every value. If you change `--model.physics` or `--model.pattern`, also give `--recipe='{"setting": {...}}'`; otherwise `train` refuses, because the weight card would describe a setting that was not trained.

To make training pairs on disk first, see `patternenhancer simulate` in the [quick start](../quickstart.md#simulate). To run on a cluster, see [`launch`](../quickstart.md#launch).

### Published weights

Nineteen of the 27 published weights are Cartesian ReconResNet weights (13 with 1D variable density at 5, 10, 15 and 30 %, 4 with 2D
variable density, 2 uniform), trained on IXI T1 and on the DS6 7T MRA data. List them with
`patternenhancer list --modality mri --task recon --sampling cartesian`. On a phantom volume that was undersampled with the 30 % mask of
`reconresnet-2d-varden1d30`, the published weight `reconresnet/mri-recon-2d-varden1d30-ixit1hh` gave:

```bash
patternenhancer simulate --config reconresnet-2d-varden1d30 --input phantom.nii.gz --output sim
patternenhancer infer --weight reconresnet/mri-recon-2d-varden1d30-ixit1hh --input sim/phantom.h5 --output pub.nii.gz
patternenhancer evaluate --pred pub.nii.gz --gt phantom.nii.gz --output ev_pub
```

```text
 by group metric  n_subjects      mean  sd    median       q25       q75
all   all   ssim           1  0.850452 NaN  0.850452  0.850452  0.850452
all   all   psnr           1 32.255238 NaN 32.255238 32.255238 32.255238
all   all   rmse           1  0.024391 NaN  0.024391  0.024391  0.024391
all   all  nrmse           1  0.024391 NaN  0.024391  0.024391  0.024391
```

The input is a phantom, not a brain, and the weight was trained on brain slices, so this number says only that the chain runs.

### Notes

- `reconresnet-2d-varden1d30` uses `norm: legacy` and a fixed mask file (`1DVarden30`), as the published weights do. Read the
  [magnitude-scale caveat](../limitations.md#normalisation-legacy) before comparing intensities.
- The complex recipe gives magnitude data a smooth synthetic phase (`phase: {}`). Real complex data on disk need no `phase`.
- The complex recipe ends with soft data consistency. The hard one puts the noise of the measurements back into the image: with a
  perfect network and noise at 25 dB it reached SSIM 0.946 on IXI slices, the soft one 0.986.
- `snr_db` is the noise per k-space sample relative to the RMS of the true image, the same for every mask and trajectory. The recipes'
  25 dB give a signal-to-noise ratio of about 40 in the tissue of a fully sampled IXI magnitude image.
- `reconresnet-2d-cartesian-multicoil` uses simulated coil maps and noise. Neither multi-coil recipe has seen real multi-coil data.
- `infer` on multi-coil k-space estimates the coil maps with ESPIRiT when the file has none. It needs at least 8 fully sampled central
  lines, and stops with an error below that.
