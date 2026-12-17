# Troubleshooting

This page lists the messages that the code gives, grouped by topic, with the cause and what to do. Parts in `<...>` differ from case to case. A short FAQ is at the end. Research use only.
Not a medical device.

General rules that save time:

- Read the **last line** of an error. Most errors in this software are written for people and say what to change.
- Repeat the command with `--trainer.limit_train_batches=2 --trainer.max_epochs=1` (train, finetune, pcct) or on a tiny input
  before you start a long job.
- A `Traceback` that ends in your own wrong argument (`ValueError`, `KeyError`, `FileNotFoundError` with a plain message) is a usage error, not a bug.
- Start-up takes 10 to 20 seconds on a slow network file system, because the whole framework is imported. That is not a hang.

## Install

| Message | Cause | Fix |
| --- | --- | --- |
| `CUDA error: no kernel image is available for execution on the device` | The installed PyTorch does not support this (older) GPU. | Install the CUDA 12.6 build first, see [install](install.md#from-pypi). |
| `...: the GUI needs the extra gui (pip install patternenhancer[gui])` | Gradio is not installed. | `pip install -e ".[gui]"` (from a checkout, see [install](install.md)). |
| `ImportError: ct-cone needs astra-toolbox (GPLv3): pip install patternenhancer[cone]` | A cone-beam recipe was used, ASTRA is missing. | Install the extra `cone`. It needs a CUDA GPU. |
| `ImportError: explain needs captum: pip install 'patternenhancer[xai]'` | `patternenhancer explain` without Captum. | Install the extra `xai`. |
| `ModuleNotFoundError: No module named 'ismrmrd'` when reading a raw ISMRMRD file | The optional reader is missing. | Install the extra `raw`. |
| `patternenhancer: command not found` | The environment with the package is not active. | Activate it, or call `python -m patternenhancer.Bridge.cli`. |
| A `FutureWarning` about `torch.jit.script` or `srun` hints from Lightning | Library warnings. | Harmless. The `srun` hint appears when SLURM is on the `PATH` but you run on a login or interactive shell. |

## Weights and downloads

| Message | Cause | Fix |
| --- | --- | --- |
| `KeyError: "unknown weight 'nope/x': see patternenhancer list, give its folder, or add the folder that holds it to PATTERNENHANCER_WEIGHTS_PATH"` | The id is not in the lock file or in any weights folder. | Check the spelling with `patternenhancer list`. Or give the **folder** of the weight, or add the folder that holds it to `PATTERNENHANCER_WEIGHTS_PATH`. See [configuration](configuration.md#where-weights-are-looked-for). |
| `FileNotFoundError: <id> is not in this image and downloads are off (HF_HUB_OFFLINE=1)` | Offline mode is on and the weight is not on disk. | Put the weight into a folder on `PATTERNENHANCER_WEIGHTS_PATH` (`patternenhancer weights fetch <folder>` on a machine with internet), or unset `HF_HUB_OFFLINE`. |
| `<id>: first use, downloading from huggingface.co/<repo> to <cache>`, then `<id>: huggingface.co cannot be reached. Run this once where there is internet and keep the cache (<folder>), or use the full container image, which has every weight inside` | No route to the Hub. The download is tried five times first. | Run the command once on a machine with internet and keep the cache folder, or copy it. Or use the `full` [container](containers.md). |
| `<id>: the owner of huggingface.co/<repo> asks you to accept terms first. Log in there, press the button, then set HF_TOKEN ...` | A gated repository. | Accept the terms on the web page with your account, create a token, `export HF_TOKEN=...`, repeat. |
| `<id>: cannot write to <cache> (<reason>): set PATTERNENHANCER_CACHE to a folder with space (in a container: one that is bound)` | The cache is read-only, full or over quota. | Set `PATTERNENHANCER_CACHE` to a writable folder. In Apptainer with `--containall` or `--no-home`, bind a folder and name it. |
| `ValueError: <id>: model.safetensors has hash <a>, expected <b>` | The file is damaged, changed or a different weight under the same id. | Download again. Do not use the weight. `patternenhancer weights verify` checks all local weights. |
| `ValueError: <id>: neither the card nor the lock file has a SHA-256; refusing to load an unverified weight` | A weight folder without a hash (hand-made). | Make it with `train`, `finetune` or `weights add`, which write the hash. |
| `ValueError: <id> is here, but not the version with hash <h>` | A chain or card names a parent version you do not have. | Get that exact version, or fine-tune again from the one you have. |
| `warning: there are different weights called <id>; taking <path>. To choose another, give its folder or <id>@<hash>` | Two folders on your weight path have the same id. | Give the folder or `id@hash`, or remove the extra one. |
| `RuntimeError: this model has no weights: give pretrained (a file, or true to download them), or load a weight folder` | A network of the plug-and-play family (`drunet-pnp`, `ram`) was built without `pretrained` and not loaded from a weight folder. | Use `pcct zero-shot`, which writes a folder with the weights, or give `pretrained`. |
| `RuntimeError: <loss>: pretrained: true downloads the ImageNet weights, but offline mode is on` | A perceptual loss with ImageNet weights, offline, and no copy in `TORCH_HOME`. | Fetch once online, or set `TORCH_HOME` to the folder with `checkpoints/` (see [configuration](configuration.md#offline-mode)). |

## Containers

None of these were run: no Apptainer or Docker was available. See [containers](containers.md) and the [patient data note](patient-data.md).

| Message or symptom | Cause | Fix |
| --- | --- | --- |
| `neither apptainer nor singularity found` (in a job made by `launch --container`) | The compute node has no runtime on its `PATH`. | Load the module before, or add the line to your own script. |
| The job stops at once with a message from the runtime about the `.sif` file or a bind source | A wrong path. `launch` does not check them. | Use absolute paths that exist **on the compute node**. |
| No GPU in the container | `--nv` missing. `launch` adds it when `--gpus` or `--gres` is set. | Add `--nv` to your own `apptainer` command. |
| `cannot write to <cache>` or logs missing in the container | The container file system is read-only. | Bind a host folder as the working directory and name `PATTERNENHANCER_CACHE`. See [containers](containers.md). |
| Weights downloaded every time in Docker | No volume on `/cache`. | `-v <host folder>:/cache`. |
| `Device or resource busy` on `pymp-...` | See [GPU and system](#gpu-memory-and-system), last row. | |

## GPU memory and system

| Message or symptom | Cause | Fix |
| --- | --- | --- |
| `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate ...` | The batch, the patch or the volume does not fit. 3D networks and `fine` simulation grids are the usual cause. | Lower `--data.batch_size`; use smaller patches (`patch_size`, or `--patch` in `pcct test`); use `--trainer.precision=16-mixed`; train with `--trainer.accumulate_grad_batches=N` to keep the effective batch. Measure first: `patternenhancer profile --arch <name> --shape 1 1 64 64 64 --device cuda` prints a JSON record with `parameters`, `macs`, `peak_memory_mb` and `seconds` (the memory is `null` on the CPU; the CUDA run was not tried here). On a shared GPU, check how much memory you were given. |
| `infer` runs out of memory on a large volume | The whole volume goes through the network. | Use `--device cpu` for a one-off, or a model that works patch by patch (`pcct` weights do). |
| It uses the CPU although a GPU exists | `torch.cuda.is_available()` is false, or `CUDA_VISIBLE_DEVICES` is empty. | `python -c "import torch; print(torch.cuda.is_available())"`. Check the driver and the PyTorch build. |
| `OSError: [Errno 16] Device or resource busy: '.../pymp-...'` at the end of a run | The clean-up of a multiprocessing temporary folder at exit. The weight was written before it. | Ignore it, or set `TMPDIR` to a local disk. |
| Training is very slow at start-up | The first epoch builds data workers, and the file system is slow. | `--data.num_workers=0` for tiny tests. Set `TMPDIR` to a fast disk. |
| `The 'train_dataloader' does not have many workers which may be a bottleneck` | Lightning advice. | Increase `--data.num_workers` up to the number of cores you have. |

## Data and shapes

| Message | Cause | Fix |
| --- | --- | --- |
| `FileNotFoundError: DATA/CT/val does not exist` | The path is wrong. **The recipes ship with placeholder data paths beginning `DATA/`.** Give your own with `--data.train` and `--data.val`, see [train](guide/train.md). |
| `ValueError: no reader for <path>; known formats: ...` | The file exists, but its format is unknown. See [file formats](guide/data-formats.md). |
| `<path> exists, and nothing is overwritten` | `infer` never overwrites. | Choose a new `--output`, or remove the old one. In the GUI with a scheduler, give an output **folder** (see [GUI](guide/gui.md)). |
| `<a> and <b> would both be written to <target>: run them with different --output` | Two inputs give one output name. | One `--output` folder per input, or rename. |
| `<id> was trained for {...}, not for {...}. Use finetune to adapt it, or --force to run it anyway.` | The setting that you asked for (`--modality ct` ...) differs from the weight's. | Choose a fitting weight with `patternenhancer list`, fine-tune, or accept the risk with `--force`. A weight is only valid for the setting it was trained for. |
| `ValueError: <path>: 1 missing slice(s) (gaps in the positions)` | A DICOM series with a gap. The same text in `audit.csv`: `missing slices`. | Find the missing files, or leave that series out. |
| `ValueError: <path> holds 15 series (<uid>, ...); point at one series folder` | A folder with several DICOM series. | Point `--input` at one series folder, or use `cohort audit --links` and give a link folder. |
| `<path>: non-uniform slice spacing`, `duplicate slice positions`, `slices differ in orientation, pixel spacing or matrix size`, `modality ..., only CT and MR are supported` | The series cannot be read as one volume. | Fix the series, or resample it. See [cohorts](guide/cohort.md#what-problem-means). |
| `<subject>: shape (...), but the recipe is 2d` / `3d` (simulate) | The volume has the wrong number of dimensions for the recipe. | Use a recipe of the right `dim`. |
| `<path>: images of (...), the recipe's operator is for (...)` (simulate) | The operator was built for another image size. | Set `model.physics.img_size`, or crop or resize. |
| `shapes differ: (...) and (...)` (metrics) | Prediction and reference differ in shape. | Resample to the same grid before comparing. |
| `no ground truth for: ...`, `subjects without a row in the meta csv: ...` (evaluate) | File names of predictions and ground truth do not match; the meta table lacks subjects. | Use the same file stems. Give `--meta` a `subject` column. See [evaluate](guide/evaluate.md). |
| `the slices are X mm apart; this model is for Y mm` (super-resolution) | The input's slice distance differs from the training by more than 5 %. | Resample, or use a weight for that distance. |
| `... patches need a simple ratio` | The voxel ratio of high and low resolution is not a small fraction. | Choose an HR spacing that gives a simple ratio. |
| `--data needs --cohort, the output of patternenhancer cohort split: patients must not be in two splits` (`pcct`) | `--data` given without `--cohort`. | Add `--cohort <folder of cohort split>`. |
| `the high-resolution slices are X mm apart, the recipe says Y mm: calibrate on these data, or give --model.physics.spacing` | The thin series has a different slice distance. | Resample, or calibrate so that the `--degradation` block has the right `spacing`. The message's hint does not work: the check ignores a command-line `--model.physics.spacing` (see [pcct](guide/pcct.md#limits)). |

## Training diverges or outputs NaN

| Symptom | Cause | Fix |
| --- | --- | --- |
| `ValueError: the training diverged, <name> is not finite: no weight was written` | A weight became `NaN` or infinite. See below. | Lower `--model.lr` by 10 times; use `--trainer.precision=32` (mixed precision can overflow); check the data for `NaN` and a wrong scale (HU against 0 to 1); use `--trainer.gradient_clip_val=1`. Nothing is installed from a diverged run. |
| `val_loss` is `nan` from the first step | Bad input values, or a learning rate far too high. | Look at one batch with the GUI or `evaluate`. Set `--trainer.detect_anomaly=true` to find the layer. |
| Loss does not fall | Learning rate too low or too high; normalisation does not suit the data. | Try `--model.lr` times 0.1 and times 10 for a few epochs. For CT, read the units: `hu`, `mu`, `max` (the recipe's `units` option). |
| The output image is flat, or a constant | `norm` or `window` of the weight does not fit your data. | A weight sees its input through its own `norm`, `window` and `representation`, and fine-tuning keeps them. Give it data in the same units. |
| `ValueError: --model.physics... is not what the recipe's setting says, and the card would be wrong: describe the new setting too` | You changed `model.physics` or `model.pattern` on the command line without saying what the new setting is. | Add `--recipe='{"setting": {...}}'`. See [training](guide/train.md). |
| `<output> already holds a finished weight` | The same `--output` was used twice. | Choose a new folder. A repeated command only continues an **unfinished** run. |
| `<output> holds an interrupted run of something else (<file>): choose another output` | The recipe, the parent or the data of the new command differ from the interrupted one. | Choose a new `--output`, or restore the old command. |

Reproduction of the first row, a learning rate that is too large:

```bash
patternenhancer train --config reconresnet-2d-varden1d30 --output wnan --model.lr=1e15 --trainer.max_epochs=2 \
    --trainer.limit_train_batches=5 --trainer.limit_val_batches=1 --trainer.accelerator=cpu --trainer.precision=32 \
    --trainer.enable_progress_bar=false --data.num_workers=0
```

```text
`Trainer.fit` stopped: `max_epochs=2` reached.
ValueError: the training diverged, intialConv.1.weight is not finite: no weight was written. The same command now starts again from the beginning; give it a lower learning rate
```

(`intialConv` is the spelling of that layer in the code.) The folder `wnan/` then holds only `run/`, with the checkpoints of the diverged run. A learning rate of `1e38`
does not even get that far: `RuntimeError: value cannot be converted to type float without overflow`.

After this error the same command starts again from the beginning, because the broken checkpoint is put aside as
`run/checkpoints/diverged.ckpt`. Change something first, for example the learning rate. If **you** stop a run whose loss is already `NaN`, remove
`<output>/run` before you start again: the command would continue from the broken state.

## Cone-beam CT and ASTRA

| Message or symptom | Cause | Fix |
| --- | --- | --- |
| `ImportError: ct-cone needs astra-toolbox (GPLv3): pip install patternenhancer[cone]` | ASTRA Toolbox is not installed. | Install the extra `cone` (CUDA GPU needed). The images contain it. |
| Adjoint test shows a relative mismatch above a few per cent | ASTRA projects along rays and back-projects per voxel: its adjoint is not the exact transpose. | Documented: 3e-5 for non-negative data, 5e-3 for smooth zero-mean data, and about 1.5 for white noise. Do not run long CG or LSQR with it. |
| Several GPUs | Only tested on a single GPU. | Use one GPU for cone-beam recipes. |

## Cluster and `launch`

| Message | Cause | Fix |
| --- | --- | --- |
| `nothing to run: give --config my.yaml, or a command after --` | No command after `--`. | `launch ... -- train --config NAME --output W`. |
| `the command uses {task}: add --array N` | `{task}` without an array. | Add `--array N`. |
| `--mem 'lots': use a number with K, M, G or T, for example 8G` and `--time 'soon': use HH:MM:SS or D-HH:MM:SS` | Wrong format. | Use `16G` and `02:00:00`. |
| `--nodes > 1 is only supported on SLURM` | PBS or LSF with several nodes. | Use one node. |
| An error printed by `sbatch`, `qsub` or `bsub` | Your site's SLURM refuses the request (partition, memory, account). | `launch` prints the scheduler's own message and exits with its code. Fix the option, or print the script with `--dry-run`, edit it, and submit it yourself. |
| The job starts but has no log | The `--logs` folder was missing, or the scheduler cannot write to it. | `launch` creates it on a real submission, not on `--dry-run`. |
| `patternenhancer: command not found` or missing variables in a PBS job | PBS passes on only the variables of its `#PBS -v` line. | Set the others inside your command, or use a container. See [launch](guide/launch.md). |
| A PBS or LSF script fails | Never run on a real scheduler. | Compare the printed script with your site's documentation; report differences. |
| Job killed at the time limit | `--time` too short. | Raise it and **run the same command again**: `train` continues from `<output>/run/checkpoints/last.ckpt`. |

All of `launch`'s messages are in the [launch page](guide/launch.md#errors).

## GUI

| Message or symptom | Cause | Fix |
| --- | --- | --- |
| `--root <path> is not a folder` | Wrong path. | Give an existing folder. |
| `<path> is outside the allowed folders: <roots>` | The path is not under a `--root`. | Restart the GUI with that folder as a `--root`, or move the data. |
| `';': write extra options as --key=value` | An extra option that is not `--key=value`. | Write `--trainer.max_epochs=1`. |
| `a job is already running: cancel it first` | One job per GUI process. | Press **Cancel the running job**, or wait. |
| `<file> exists: choose another name or tick overwrite` / `the file name must end in .yaml or .yml` | Configure tab, **Save**. | Tick *overwrite*, or change the name. |
| `invalid: ...` after **Validate** | The YAML does not pass LightningCLI. | Read the last lines: they name the option. |
| `the preview is for 2D recipes; run the whole set to see the others` | Simulate tab, 3D recipe. | Use **Simulate the whole set**. |
| `shape differs from the reference: no metrics` | View tab: shapes differ. | Resample to the same grid. |
| Browser shows a login form again, `401` | Wrong or old password. The password is new at every start. | Use the one printed at the latest start. |
| The page does not open from another computer | By design, it listens on `127.0.0.1` only. | Use an SSH tunnel. See [GUI](guide/gui.md#use-it-from-another-computer). |
| The log of a finished job is gone after a restart | The page does not remember jobs. | Read `<output>.gui/gui.log`. |

## FAQ

**Can I use the results for diagnosis or treatment?** No. This is research software and not a medical device. Outputs are marked
`DERIVED` and "AI-processed, research use only". See [intended use](intended-use.md) and [limitations](limitations.md).

**Does it send my data anywhere?** No. There is no telemetry and nothing is uploaded, except by `weights push --push` when you ask for it.
Downloads are only weights, from Hugging Face, and only when you use a weight that is not on disk. See [configuration](configuration.md#offline-mode).

**Do I need a GPU?** Not for the small examples and for tests (use `--trainer.accelerator=cpu` and `--device cpu`). Real training needs one. The cone-beam operator needs a CUDA GPU.

**Which weight, recipe or model should I use?** Ask the registry: `patternenhancer list --modality mri --task recon`, or the Find tab of the [GUI](guide/gui.md).
Then read the [model zoo](model-zoo.md) and the [cards](cards.md).

**How do I continue an interrupted training?** Run the same command with the same `--output`. See [launch](guide/launch.md#resuming).

**Why is my command refused although it looks right?** Check the setting of the weight with `patternenhancer list`; `infer` refuses a weight trained for another setting unless
you add `--force`.

**Can the results be reproduced exactly?** The default seed is 1701. A run records the version, the commit and the settings in the weight's card
(`README.md`) and in the `run/` folder. Exact equality on GPU depends on drivers and library versions.

**Where are my files?** See [configuration](configuration.md#where-files-are-written).

**How do I add my own model or loss?** See [extending](guide/extending.md) and the [Python API](guide/python-api.md).

**How do I cite it?** See `CITATION.cff` in the repository and [licensing](licensing.md).

**Something is wrong and none of this helps.** Run the failing command again with the smallest input that still fails, keep the **last** lines of the output, the
command, the version (`patternenhancer --help` works without data; `python -c "import patternenhancer; print(patternenhancer.__version__)"`), and report them without any
patient data or real paths.
