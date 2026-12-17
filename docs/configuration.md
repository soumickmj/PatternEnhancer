# Configuration

This page lists every setting that is **not** an option of a command: the environment variables the software reads, the folders it
writes to, where weights and recipes are looked for, how to work offline, and which setting wins when the same thing is set in two
places. For the options of each command see [every option](cli-reference.md). Research use only. Not a medical device.

There is no configuration file. Everything is set by environment variables, by command-line options and by the YAML recipe of a run.

## The short version

For a shared machine with a small home folder, put all caches on a big disk once, in your shell start-up file:

```bash
export PATTERNENHANCER_CACHE=/big/disk/patternenhancer-cache   # weights, Hugging Face files, torch files
export PATTERNENHANCER_WEIGHTS_PATH=/big/disk/weights          # weights you or your site keep (optional)
export MPLCONFIGDIR=/big/disk/mpl TMPDIR=/big/disk/tmp         # not ours, but they fill small homes too
```

To see what a variable does, set it for one command: `PATTERNENHANCER_CACHE=/tmp/x patternenhancer list`.

## Environment variables

### Read by PatternEnhancer

| Variable | Default | Meaning |
| --- | --- | --- |
| `PATTERNENHANCER_CACHE` | `~/.cache/patternenhancer` for weights; Hugging Face and torch keep their own defaults | One folder for every download. Weights downloaded by id go to `<cache>/weights`; old-format Hugging Face repositories are first kept in `<cache>/legacy_hub`. If it is set, it also points the Hugging Face cache to `<cache>/huggingface`, the downloader's temporary files to `<cache>/xet` and `TORCH_HOME` to `<cache>/torch`, **unless you set those yourself** (see [precedence](#cache-variables)). |
| `PATTERNENHANCER_WEIGHTS` | none | One folder with weights, searched first. It is the folder baked into the container images (`/opt/patternenhancer/weights`). |
| `PATTERNENHANCER_WEIGHTS_PATH` | none | Several folders with weights, separated by `:` (the operating system's path separator). Searched after `PATTERNENHANCER_WEIGHTS`. The **first** entry is also where `patternenhancer weights add` and `weights lock` work when you give no `--root`. |
| `PATTERNENHANCER_PSEUDONYM_KEY` | none | Secret for the HMAC-SHA-256 that makes patient and series pseudonyms (`cohort audit`, and the `subject` of every DICOM volume that is read). Without it the pseudonym is a plain hash that can be recomputed from a list of IDs. Use one value for the whole study. See [cohorts](guide/cohort.md#pseudonyms). |

Only these four are read by the software itself. The variables `PATTERNENHANCER_LEGACY`, `PATTERNENHANCER_LEGACY_WEIGHTS` and
`PATTERNENHANCER_IXI` are read by the test suite only (folders of the old reference code and the IXI images). You do not need
them.

### Read by the libraries underneath

| Variable | Used by | Meaning |
| --- | --- | --- |
| `HF_HUB_OFFLINE` | Hugging Face Hub, and checked by PatternEnhancer | `1` switches downloads off: a weight that is not on disk, a pretrained network of the zero-shot CT models and the ImageNet weights of the perceptual losses fail at once with a clear error, see [Offline mode](#offline-mode). |
| `HF_HOME` | Hugging Face Hub | Base folder of the Hugging Face cache (default `~/.cache/huggingface`). If it is set, `PATTERNENHANCER_CACHE` does **not** move the Hugging Face cache. |
| `HF_HUB_CACHE`, `HF_XET_CACHE` | Hugging Face Hub | The model files, and the temporary files of the fast downloader. Set from `PATTERNENHANCER_CACHE` unless you set them. |
| `HF_TOKEN` | Hugging Face Hub | Access token. Needed for a weight whose owner asks you to accept terms (the error says so), and for `weights push --push`. |
| `TORCH_HOME` | PyTorch, torchvision | Folder for torchvision weights (the ImageNet networks of the perceptual losses). Set from `PATTERNENHANCER_CACHE` unless you set it. |
| `TRANSFORMERS_OFFLINE` | Hugging Face libraries | Set to `1` in the images next to `HF_HUB_OFFLINE`; the PatternEnhancer code does not read it. |
| `MPLCONFIGDIR` | Matplotlib | Folder for Matplotlib's font cache. Set it to a writable folder if your home is read-only or full (a read-only home gives a warning, not an error). |
| `TMPDIR` | Python, PyTorch | Where temporary files go. Training with several workers makes many; on a small `/tmp` set it to a big disk. |
| `CUDA_VISIBLE_DEVICES` | CUDA | Which GPUs the process sees. `CUDA_VISIBLE_DEVICES=` (empty) forces the CPU. The commands also take `--device` (`infer`) or `--trainer.accelerator` and `--trainer.devices` (`train`, `finetune`). |
| `OMP_NUM_THREADS` | OpenMP, PyTorch | CPU threads per process. On a shared node, set it to the number of cores you were given. |
| `GRADIO_TEMP_DIR` and others | Gradio | Only for the [GUI](guide/gui.md). The GUI itself sets `GRADIO_ANALYTICS_ENABLED=False` before Gradio is loaded. |
| `HF_HUB_DISABLE_TELEMETRY`, `DO_NOT_TRACK`, `ANONYMIZED_TELEMETRY` | Hugging Face, others | Set to switch telemetry off in the container images. PatternEnhancer sends no telemetry itself. |

### Set by PatternEnhancer for the programs it starts

| Variable | Set by | Meaning |
| --- | --- | --- |
| `PYTHONUNBUFFERED=1` | The [GUI](guide/gui.md) | For the jobs it starts, so that the log fills line by line. |
| `SRUN_CPUS_PER_TASK` | [`launch`](guide/launch.md), in the script, for several GPUs on SLURM | Copy of `SLURM_CPUS_PER_TASK`, because `srun` of SLURM 22.05 and later does not inherit it. |
| `SLURM_ARRAY_TASK_ID`, `PBS_ARRAY_INDEX`, `LSB_JOBINDEX` | The schedulers; read by the job script of `launch --array` | The index that replaces `{task}`. |
| `PBS_O_WORKDIR` | PBS; read by the PBS script | The script changes to the directory you submitted from. |

PBS jobs pass on only the variables named in the script's `#PBS -v` line: `PATH`, `VIRTUAL_ENV`, `HF_HOME`, `HF_HUB_OFFLINE`,
`PATTERNENHANCER_WEIGHTS`, `PATTERNENHANCER_WEIGHTS_PATH` and `PATTERNENHANCER_CACHE`. All others, including `TORCH_HOME`, `HF_TOKEN`
and `PATTERNENHANCER_PSEUDONYM_KEY`, must be set in the job itself, for example by a wrapper command. SLURM and LSF pass on your
whole environment by default.

### Used when building the containers

Only for `containers/build.sh` and `containers/release.sh` (see [containers](containers.md)): `SIF_BUILD_FLAGS` (for example
`--fakeroot`), `OUT`, `SIGN_KEY`, `TORCH_CUDA_ARCH_LIST` (a build argument), and for publishing `GHCR_OWNER`, `DOCKERHUB_USER`,
`HF_REPO`, `HF_TOKEN` and `ZENODO_TOKEN`. The images themselves set `PATTERNENHANCER_WEIGHTS`, and in the `full` image also
`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_CACHE` and `TORCH_HOME` pointing into
`/opt/patternenhancer/weights/third-party`. The Docker image sets `PATTERNENHANCER_CACHE=/cache` and `HF_HOME=/cache/huggingface`.

## Where weights are looked for

`--weight` takes one of four things. They are tried in this order:

1. **A folder** that holds `model.safetensors` (and `config.json`, `README.md`): used as it is.
2. **`hf://<repository>[@<revision>]`**: downloaded to the cache, then used.
3. **An id**, `arch/name`, optionally `arch/name@<start of the hash>`. The weights stored next to the one being
   adapted come first (the earlier stages of a chain), then the registry. The registry is the lock file
   `Cargo/weights.lock.json` (published weights, downloaded when first used) together with every weight **folder found on disk**
   under, in this order: `PATTERNENHANCER_WEIGHTS`, each folder of `PATTERNENHANCER_WEIGHTS_PATH`, and `<cache>/weights`. A folder
   on disk wins over the lock-file entry with the same id. Each root is searched recursively for `model.safetensors`.
4. A name that is none of these stops with `unknown weight`, see [troubleshooting](troubleshooting.md#weights-and-downloads).

If two different weights on disk have the same id, a warning names them with their hashes, and the first one is used. Give the folder,
or `id@<hash>`, to choose.

Every weight is checked against its SHA-256 before it is loaded: the one in the lock file for published weights, the one on the card
for others. A weight without any hash is refused. See [weights](weights.md).

## Where recipes are looked for

`--config NAME` takes either a **YAML file** (if a file of that name exists, it wins, also when a recipe has the same name) or the **name
of a recipe** that ships with the software: the file name without `.yaml`, in `executors/*/recipes/` of the installed package. User
recipes are not searched by name: give the path. A recipe may name a `recipe: base:` file; it is looked up **in the folder of the
recipe that names it**, so keep a user recipe and its base together. Names and settings of all recipes: [recipes](recipes.md) and
[recipe reference](recipe-reference.md). `patternenhancer list` only shows the shipped recipes.

## Where files are written

Nothing is written to your home folder except the caches below. Outputs go where you point them; existing results are never
overwritten without saying so.

| What | Where | Written by |
| --- | --- | --- |
| A new weight | `--output`: `model.safetensors`, `config.json`, `README.md` (the card) | `train`, `finetune`, `chain`, `pcct` |
| Checkpoints, logs, resolved config of a training run | `<output>/run/` (TensorBoard logs in `lightning_logs/`, `checkpoints/last.ckpt` is what a repeated command continues from, `card.json` or `stage.json` say what the run was made of) | `train`, `finetune`, `chain`, `pcct` |
| Logs when `Engine` is used from Python without an `output` | `lightning_logs/` in the current folder (the default of Lightning) | the Python API |
| Reconstructed image and its record | `--output` (a file, or a folder for DICOM). The record is `<written file or series folder>.json` next to the result. `--uncertainty` adds a second NIfTI. | `infer` |
| Simulated training pairs and `manifest.json` | `--output` | `simulate` |
| Metrics, tables, figures | `--output` | `evaluate`, `explain`, `pcct test` |
| Downloaded weights | `<PATTERNENHANCER_CACHE>/weights`, or `~/.cache/patternenhancer/weights` | any command that uses an id from the lock file |
| Hugging Face and torch files | `HF_HOME`, `HF_HUB_CACHE`, `TORCH_HOME` (or below `PATTERNENHANCER_CACHE`) | downloads of pretrained networks |
| Job scripts and scheduler logs | `--logs` (default `patternenhancer-jobs/` in the current folder) | [`launch`](guide/launch.md) |
| `audit.csv`, `folders-CONFIDENTIAL.csv`, `series/` | `--output` (mode `0700`) | [`cohort audit`](guide/cohort.md) |
| `splits.csv`, `assignment.csv`, `summary.json` | `--output` | [`cohort split`](guide/cohort.md) |
| `<output>.gui/` with `gui.log` and `gui_command.txt`; `gui_command.txt` also next to a saved YAML | beside the output of a job that the GUI started | [GUI](guide/gui.md) |
| New or changed weights, the lock file | the first `PATTERNENHANCER_WEIGHTS_PATH` entry or `--root`; `Cargo/weights.lock.json` | `weights add`, `weights lock` |

`gui_command.txt`, `gui.log`, the `run/` folders and `<output>.json` contain paths of your data. See the
[patient data note](patient-data.md) before you share them.

## Offline mode

Downloading is only done in three places: a weight by id from the lock file or by `hf://`, a pretrained network of the zero-shot CT
models (`pcct-drunet-pnp`, `pcct-ram`), and the ImageNet weights of the perceptual losses (`pretrained: true`). Nothing else uses the
network, and nothing is uploaded except by `weights push --push`.

To work without internet:

1. On a machine with internet, fetch everything once: `patternenhancer weights fetch <folder>` copies every weight of the lock
   file, verified, and a `third-party/` folder with the weights of other projects. Or use the `full` container image, which has them
   inside.
2. On the offline machine set `PATTERNENHANCER_WEIGHTS_PATH=<folder>` (or `PATTERNENHANCER_WEIGHTS`), and for `pretrained: true`
   networks `HF_HUB_CACHE=<folder>/third-party/hub` and `TORCH_HOME=<folder>/third-party/torch`.
3. Set `HF_HUB_OFFLINE=1`, so that a missing file is an error at once and not a wait for a timeout.

Reproduced with an empty cache:

```bash
PATTERNENHANCER_WEIGHTS_PATH= PATTERNENHANCER_CACHE=empty-cache HF_HUB_OFFLINE=1 \
    patternenhancer infer --weight reconresnet/mri-recon-2d-varden1d30-ixit1guys-s60to90 --input a.npy --output o.npy
```

```text
FileNotFoundError: reconresnet/mri-recon-2d-varden1d30-ixit1guys-s60to90 is not in this image and downloads are off (HF_HUB_OFFLINE=1)
```

## Which setting wins

### Cache variables

| You set | Result |
| --- | --- |
| only `PATTERNENHANCER_CACHE=/c` | Hugging Face files in `/c/huggingface`, `/c/xet`, torch files in `/c/torch`, weights in `/c/weights` |
| also `HF_HOME=/hf` | Hugging Face uses `/hf`. `HF_HUB_CACHE` and `HF_XET_CACHE` are **not** set from `/c`. torch and weights still use `/c`. |
| also `HF_HUB_CACHE=/mine` or `TORCH_HOME=/t` | Yours wins; the others still follow `/c`. |
| nothing | Hugging Face `~/.cache/huggingface`, torch `~/.cache/torch`, weights `~/.cache/patternenhancer/weights` |

(Checked by importing the package with each combination and printing the variables.) `PATTERNENHANCER_CACHE` is read when the
package is imported, so it must be set **before** `import patternenhancer` in Python code.

### Settings of a training run

From the weakest to the strongest:

1. The defaults of the model and of the data module.
2. The `base` recipe named in `recipe: base:`.
3. The recipe file given to `--config`.
4. For `finetune` and `chain` stages: the **parent weight's** `norm`, `window` and `representation` (the way the network sees its input) are
   put in front of your command-line options. The recipe still decides data, loss and trainer.
5. The other options on the command line (`--model.lr=1e-4`, `--trainer.max_epochs=3`, `--data.batch_size=2`). They are Lightning
   options and override the recipe and the values of step 4. `--trainer.limit_train_batches=2` is the quick way to a test run.
6. For `finetune` and `chain` stages, **last of all**: the parent's `arch` and `arch_args` are appended after every option, so they always win,
   also over `--model.arch_args=...` on the command line. To change the architecture of a parent, use the `adapt` block (see [fine-tuning](guide/finetune.md)).
7. For `pcct`: the `--degradation` block and `--data`/`--cohort` options are turned into options by the command and come **before**
   the options you add at the end, so an option you add at the end of a `pcct` command wins over the block, with the caveats in
   the [pcct page](guide/pcct.md#limits).

The weight card records what was used. `infer` uses what the **weight** was trained for: the setting you give
(`--modality`, `--task` ...) is only checked against it, and a mismatch stops the command unless you add `--force`.

### Environment or option

An option on the command line wins over an environment variable that sets the same thing: `weights add --root DIR` over
`PATTERNENHANCER_WEIGHTS_PATH`, and `--device` over what is found automatically. An environment variable never changes a recipe.

See also [troubleshooting](troubleshooting.md), [containers](containers.md), [weights](weights.md), [launch](guide/launch.md).
