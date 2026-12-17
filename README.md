# PatternEnhancer

Reconstruct images from undersampled MRI and CT data, and increase the resolution of MRI and CT images, with deep learning.
One command-line tool, one Python package and two ready-made containers.

PatternEnhancer is the successor of NCC1701. It brings together models that were published as separate repositories (ReconResNet,
PD-Net and PD-UNet, Fourier-PD, DDoS-UNet, ShuffleUNet, the Beyond Nyquist models and others) behind one registry, one training
engine and one file format for weights. In Star Trek, pattern enhancers are set up when a transporter signal is too weak, so that
the person can still be rebuilt correctly. This software does the same with images.

**Research use only. Not a medical device.** Nothing here is cleared for diagnosis or for any clinical decision. See
[intended use](docs/intended-use.md).

**Documentation: [patternenhancer.readthedocs.io](https://patternenhancer.readthedocs.io)** (the same pages are in [docs/](docs/index.md)).

## Contents

[What you can do](#what-you-can-do-with-it) · [Which way to run it](#which-way-to-run-it) · [Containers](#use-the-containers) ·
[Python installation](#install-it-in-python) · [Common tasks](#common-tasks) · [Commands](#commands) ·
[Weights](#where-weights-come-from) · [Folders](#what-is-in-this-repository) · [Help](#when-something-goes-wrong) ·
[Licence](#licence) · [Citation](#how-to-cite)

## What you can do with it

- Run one of 27 published weights on your own data (`infer`).
- Train a model from a recipe, or fine-tune a weight to another scanner, contrast or sampling pattern (`train`, `finetune`, `chain`).
- Make training pairs from fully sampled data, with noise and without the inverse crime (`simulate`).
- Measure the result (`evaluate`), map its uncertainty (`infer --uncertainty`), profile a model (`profile`) and explain an output (`explain`).
- Submit any of these to SLURM, PBS or LSF (`launch`), or use a browser interface (`gui`).

## Which way to run it

| | Full container | Slim container | Python installation |
| --- | --- | --- | --- |
| You need | Apptainer or Singularity | Apptainer or Singularity | Python 3.11 or later |
| Weights | All inside | Downloaded at the first use | Downloaded at the first use |
| Internet | Only to get the image | To get the image, then once per weight | To install, then once per weight |
| Size | 6.5 GB | 4.1 GB, plus the weights you use | PyTorch and its packages |
| Best for | Offline machines, hospital networks | Clusters and workstations with internet | Changing the code, using it from Python |

An NVIDIA GPU is optional for small tests and needed for real training.

## Use the containers

Both images have the same code and environment. Only the weights differ.

### 1. Get an image

```bash
# slim: weights are downloaded when they are first used
apptainer pull https://huggingface.co/soumickmj/PatternEnhancer-containers/resolve/main/patternenhancer-0.1.0-slim.sif

# full: every weight is inside
apptainer pull https://huggingface.co/soumickmj/PatternEnhancer-containers/resolve/main/patternenhancer-0.1.0-full.sif
```

On many clusters the program is called `singularity`; the commands here work with both. You may have to load it first, for example
with `module load singularity`. You can also [build the images yourself](docs/containers.md#build).

### 2. Try it

```bash
export PE=$PWD/patternenhancer-0.1.0-slim.sif
apptainer run $PE                                            # everything that is available
apptainer run $PE list --modality mri --pattern varden1d     # what fits a setting
apptainer run $PE infer --help                               # the options of a command
```

Whatever you write after the image is a PatternEnhancer command: `apptainer run $PE infer ...` does the same as
`patternenhancer infer ...` in a Python installation.

### 3. Work with your files

A container sees your home folder and the folders that you give it with `--bind host-folder:folder-inside`. `--pwd` chooses the
folder to work in, and `--nv` passes the NVIDIA GPU on.

```bash
apptainer run --nv --bind /path/to/my/data:/data:ro --bind $PWD:/work --pwd /work $PE \
    infer --weight reconresnet/mri-recon-2d-varden1d30-ixit1hh --input /data/scan.nii.gz --output /work/results
```

The result is in `results/` in your current folder. Beside every image there is a `.json` file that names the weight, its SHA-256
and its licence.

### 4. Where the slim image keeps weights

In `~/.cache/patternenhancer` in your home folder. If that is small, or if the compute nodes of your cluster have no internet, use
a folder of your choice and run the command once on a node that has internet:

```bash
mkdir -p /big/disk/pe-cache
apptainer run --nv --bind /big/disk/pe-cache:/cache --env PATTERNENHANCER_CACHE=/cache --bind $PWD:/work --pwd /work $PE \
    infer --weight reconresnet/mri-recon-2d-varden1d30-ixit1hh --input scan.nii.gz --output results
```

Training in a container, the browser interface, patient data, Docker and all settings: [docs/containers.md](docs/containers.md).

## Install it in Python

Python 3.11 or later, and PyTorch 2.7.1 or later, on Linux. In a new environment:

```bash
pip install patternenhancer
```

**Older NVIDIA GPU** (V100, P100, GTX 10 series) **or older driver:** the newest PyTorch no longer runs on it, and the error is `no kernel image is
available for execution on the device`. Install the CUDA 12.6 build first, then this package:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install patternenhancer
```

To change the code, or to use the example files in `docs/examples/`, install it from the repository instead:

```bash
git clone https://github.com/soumickmj/PatternEnhancer.git
cd PatternEnhancer
```

With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 && . .venv/bin/activate
uv pip install -e .
```

With pip:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .
```

Check it with `patternenhancer list`. There are optional extras, for example `pip install "patternenhancer[gui,xai]"`, or
`pip install -e ".[gui,xai]"` in the repository:

| Extra | Adds | Note |
| --- | --- | --- |
| `gui` | Browser interface (Gradio) | |
| `cone` | ASTRA Toolbox, for cone-beam CT | GPLv3, imported only when a cone-beam operator is built. It needs a CUDA GPU. If you distribute a build that includes ASTRA, the GPLv3 terms apply to that distribution |
| `raw` | ISMRMRD reader for raw k-space | |
| `xai` | Captum, for `patternenhancer explain` | |
| `dev` | pytest and ruff | |
| `docs` | MkDocs with the Material theme | |

For a computer without a GPU, install the CPU wheels of PyTorch first.

### Five-minute example

This trains a small model on random-ellipse phantoms, simulates undersampled data from a phantom volume, reconstructs it and
measures the error. Nothing is downloaded. It uses a GPU if one is visible and took 43 seconds in total on one V100. On a CPU, add `--trainer.accelerator=cpu`; the recipe is full size (256 x 256), so use
`--trainer.limit_train_batches=4` to keep step 2 short (a two-batch run took 47 seconds on our CPUs, mostly start-up).

```bash
# 1. A phantom volume, 8 slices of 256 x 256
python - <<'EOF'
import nibabel as nib, numpy as np, torch
from patternenhancer.Engineering.datasets.phantom import Phantom
data = Phantom((256, 256), length=8)
volume = torch.stack([data[i]["x"][0] for i in range(8)]).numpy()
nib.save(nib.Nifti1Image(volume.transpose(1, 2, 0).astype("float32"), np.eye(4)), "phantom.nii.gz")
EOF

# 2. Train for 3 epochs from the recipe (the recipe's own data are phantoms)
patternenhancer train --config reconresnet-2d-varden1d30 --output my-weight --trainer.max_epochs=3

# 3. Undersample the phantom to 30 % of k-space, with noise
patternenhancer simulate --config reconresnet-2d-varden1d30 --input phantom.nii.gz --output simulated

# 4. Reconstruct it
patternenhancer infer --weight my-weight --input simulated/phantom.h5 --output recon.nii.gz

# 5. Compare with the phantom
patternenhancer evaluate --pred recon.nii.gz --gt phantom.nii.gz --output metrics
```

Step 5 prints a table with SSIM, PSNR, RMSE and NRMSE. This is the output of one run (yours will differ a little):

```text
 by group metric  n_subjects      mean  sd    median       q25       q75
all   all   ssim           1  0.896537 NaN  0.896537  0.896537  0.896537
all   all   psnr           1 24.573176 NaN 24.573176 24.573176 24.573176
all   all   rmse           1  0.059066 NaN  0.059066  0.059066  0.059066
all   all  nrmse           1  0.059066 NaN  0.059066  0.059066  0.059066
```

Three epochs on phantoms give a poor reconstruction; the example shows the workflow, not the quality. `recon.nii.gz.json` records which weight (with its SHA-256) made the image and from which setting.

## Common tasks

In a container, write `apptainer run --nv --bind $PWD:/work --pwd /work $PE` in place of `patternenhancer`.

### Reconstruct with a published weight

A weight must fit your data: contrast, field strength, sampling pattern and undersampling. Find one, then run it:

```bash
patternenhancer list --modality mri --task recon --pattern varden1d --param fraction=0.3
patternenhancer infer --weight reconresnet/mri-recon-2d-varden1d30-ixit1hh --input undersampled.nii.gz --output results
```

The input is the image with the artefacts (the zero-filled reconstruction). NIfTI, DICOM folders, NPY, MAT, HDF5, fastMRI and
ISMRMRD files are read. More: [infer](docs/guide/infer.md), [file formats](docs/guide/data-formats.md).

### Test a weight on fully sampled images

Undersample them in software, reconstruct them, and compare the result with the original:

```bash
patternenhancer simulate --config reconresnet-2d-varden1d30 --input brain.nii.gz --output simulated
patternenhancer infer --weight reconresnet/mri-recon-2d-varden1d30-ixit1hh --input simulated/brain.h5 --output recon.nii.gz
patternenhancer evaluate --pred recon.nii.gz --gt brain.nii.gz --output metrics
```

This recipe expects slices of 256 x 256 pixels. More: [simulate](docs/guide/simulate.md), [evaluate](docs/guide/evaluate.md).

### Train on your own data

Put fully sampled volumes into two folders, one for training and one for validation, with different subjects:

```bash
patternenhancer train --config reconresnet-2d-varden1d30 --output my-weight \
    --data.train='{type: slices, root: data/train, crop: 256}' \
    --data.val='{type: slices, root: data/val, crop: 256}'
```

The undersampling is simulated during the training. After an interruption, give the same command again: it continues. Then use the
result with `infer --weight my-weight`. More: [train](docs/guide/train.md), [recipe list](docs/recipes.md).

### Adapt a weight to your scanner

Fine-tuning starts from a trained weight instead of from nothing. LoRA changes only a small part of the parameters:

```bash
patternenhancer finetune --weight reconresnet/mri-recon-2d-varden1d30-ixit1hh --config reconresnet-2d-varden1d30 \
    --method lora --rank 8 --output my-adapted-weight \
    --data.train='{type: slices, root: data/train, crop: 256}' \
    --data.val='{type: slices, root: data/val, crop: 256}' --trainer.max_epochs=5
```

More: [fine-tune](docs/guide/finetune.md), [training without ground truth](docs/guide/self-supervised.md).

### Run it on a cluster

```bash
patternenhancer launch --gpus 1 --time 12:00:00 --dry-run -- train --config reconresnet-2d-varden1d30 --output my-weight
```

`--dry-run` prints the job script. Without it, the job is submitted to SLURM, PBS or LSF. With `--container image.sif` it runs in a
container. More: [clusters](docs/guide/launch.md).

### Use a browser instead of commands

```bash
patternenhancer gui --root data --root results
```

It prints an address and a password. More: [browser interface](docs/guide/gui.md).

### Use it from Python

```python
from patternenhancer.Bridge.Registry import Setting, query

for card in query(Setting(modality="mri", pattern="varden1d")).ready:
    print(card.id, card.licence)
```

More: [Python interface](docs/guide/python-api.md).

## Commands

| Command | What it does |
| --- | --- |
| `list` | Weights, recipes and architectures that fit a setting (modality, task, sampling, ...) |
| `lineage` | The chain of parent weights of a weight |
| `infer` | Run a weight on NIfTI, DICOM, NPY, MAT, HDF5, fastMRI or ISMRMRD data |
| `train` | Train from scratch with a recipe; the same command continues an interrupted run |
| `finetune` | Adapt a weight: full, partial, norm tuning, LoRA, DoRA, IA3, LoHa, LoKr, OFT, self-supervised |
| `chain` | Several training stages, each starting from the weight of the one before |
| `simulate` | Make checked training pairs from fully sampled or high-resolution data |
| `evaluate` | SSIM, PSNR, RMSE, NRMSE, subgroup summaries and paired Wilcoxon tests |
| `profile` | Parameters, multiply-accumulate operations, memory and time of a model |
| `weights` | `add`, `lock`, `fetch`, `verify` and `push` weights |
| `launch` | Submit any command to SLURM, PBS or LSF, or run it with bash |
| `gui` | Browser interface on localhost |
| `explain` | Attribution map of an image-space network (Captum) |
| `cohort` | Audit a DICOM tree; split patients with one scanner held out |
| `pcct` | Photon-counting CT super-resolution: calibrate, zero-shot, adapt, scratch, test |

Each command with real output: [quick start](docs/quickstart.md). Every option: [command reference](docs/cli-reference.md).

## Where weights come from

A weight is a folder with `model.safetensors`, `config.json` and a `README.md` whose front matter is the weight card. The
code looks for weights in this order:

1. `PATTERNENHANCER_WEIGHTS`: one folder, set inside the container images, which hold the weights they were built with.
2. `PATTERNENHANCER_WEIGHTS_PATH`: further folders separated by `:`. Use it for private weights and for sites without internet.
3. The download cache: `$PATTERNENHANCER_CACHE/weights`, by default `~/.cache/patternenhancer/weights`.
4. `Cargo/weights.lock.json`. Each entry names the original public Hugging Face repository and the exact revision of one weight.
   The old-format repository is converted to the `safetensors` layout on download and checked against the SHA-256 in the lock
   file. A local copy wins over a lock entry with the same id.

`HF_HUB_OFFLINE=1` switches downloads off. `patternenhancer weights fetch <folder>` copies every locked weight into a folder, verified.
`patternenhancer weights verify` checks the local weights against their cards. More in [weights](docs/weights.md).

## What is in this repository

| Folder | Content |
| --- | --- |
| `Bridge/` | Command line, engines, registry, and the networks (`Bridge/WarpDrives/`) |
| `Engineering/` | Operators, simulation, file formats, losses, metrics, fine-tuning methods |
| `executors/` | Recipes, by task |
| `TenForward/` | Evaluation, profiling, explanation |
| `Viewscreen/` | Browser interface |
| `Shuttlebay/` | Job scripts for clusters |
| `Transporter/` | Conversion of old checkpoints |
| `Cargo/` | Lock file of the weights, masks, trajectories, geometries |
| `containers/` | Recipes of the two images |
| `docs/`, `tests/` | Documentation and tests |

The words setting, recipe, operator and weight are explained in [concepts](docs/concepts.md).

## When something goes wrong

1. [Troubleshooting](docs/troubleshooting.md) lists error messages with their causes.
2. Read the [known limitations](docs/limitations.md) before you rely on a number. The main points: training data are simulated; the
   published weights come from single-coil magnitude images; legacy recipes commit the inverse crime; the cone-beam operator is
   not an exact adjoint pair.
3. Open an issue with the command and the full error. Never attach patient data.

To contribute, read [extend](docs/guide/extending.md) and the [developer contract](docs/contract.md), then run `pytest` and
`ruff check .`.

## Licence

The code is Apache-2.0, see [LICENSE](LICENSE); parts come from earlier repositories with their own notices, listed in
[NOTICE](NOTICE). **The weights are licensed separately, by their training data**: CC BY-SA 4.0 (IXI), CC BY-NC-SA 4.0 (CHAOS, no
commercial use) or Apache-2.0 (DS6). See [docs/licensing.md](docs/licensing.md). The containers
include the ASTRA Toolbox (GPLv3), see `containers/ASTRA-NOTICE.md`.

## How to cite

Cite the paper of the model you use. [CITATION.cff](CITATION.cff) lists all of them with their DOIs. GitHub shows a "Cite this
repository" button for the software itself.
