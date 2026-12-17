# Running on a cluster: `patternenhancer launch`

`patternenhancer launch` turns any `patternenhancer` command into a job script for SLURM, PBS, LSF or plain bash, saves the script and
submits it. It can also run the command inside an Apptainer or Singularity container and fan one command out into an array of
tasks. This page lists every option, shows the script made for each scheduler, and explains where logs go and how to continue an
interrupted run. Research use only. Not a medical device.

!!! warning
    SLURM and bash have been used for real. The PBS and LSF scripts have **never run on a real scheduler**: they are only checked as text.
    Read the printed script (`--dry-run`) before your first job, above all on PBS or LSF, and with `--container`.

## A first example

Always look at the script first. `--dry-run` prints it and submits nothing, creates no folder and writes no file:

```bash
patternenhancer launch --backend slurm --dry-run --logs jobs --gpus 1 --time 02:00:00 --name demo -- \
    infer --weight my-weight --input data/volume.nii.gz --output out/volume.nii.gz
```

```text
#!/bin/bash
#SBATCH --job-name=demo
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16384M
#SBATCH --time=2:00:00
#SBATCH --output=/work/jobs/demo-%j.out
#SBATCH --gres=gpu:1
set -euo pipefail
patternenhancer infer --weight my-weight --input data/volume.nii.gz --output out/volume.nii.gz
```

The path in `--output` is always absolute: `--logs` is resolved first. Without `--dry-run` the same command saves the script as
`jobs/demo-<YYYYmmdd-HHMMSS>.sh`, prints `script: <that path>` and calls `sbatch` on it.

The command that the job runs follows `--`. Everything before `--` belongs to `launch`. Everything after is passed to
`patternenhancer` unchanged, word by word, and quoted for the job shell, so spaces, quotes and `$` in paths are safe.

## How it works

1. `launch` checks the options (see [Errors](#errors)).
2. It fills the template of the backend (`Shuttlebay/templates/slurm.sh`, `pbs.sh`, `lsf.sh` or `local.sh`).
3. With `--dry-run` it prints the script and stops.
4. Otherwise it creates the `--logs` folder, writes the script there and submits it:
   `sbatch script`, `qsub script`, `bsub < script` (LSF reads `#BSUB` lines from standard input only), or `bash script`
   for the local backend.
5. The exit code of `launch` is the exit code of the submit command, or of the script for the local backend. The job id is
   printed by the scheduler, not by `launch`.

`launch` does not wait for the job, does not poll it and does not know whether it finished. When the output of the local backend
is redirected to a file, the line `script: <path>` can appear after the output of the job, because it is buffered.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--backend` | `auto` | `slurm`, `pbs`, `lsf`, `local` or `auto`. `auto` takes the first of `sbatch`, `qsub`, `bsub` found on `PATH`, in that order, and otherwise bash. On a login node that has several, name the backend. |
| `--config NAME` | none | Shortcut for `-- train --config NAME --output NAME` (for a file: its name without the ending) |
| `--gpus N` | `0` | GPUs per node. Becomes `--gres=gpu:N` (SLURM), `ngpus=N` (PBS) or `-gpu "num=N"` (LSF). Also the number of tasks per node on SLURM. |
| `--nodes N` | `1` | Nodes. More than 1 only on SLURM. |
| `--cpus N` | `4` | CPU cores per node. |
| `--mem SIZE` | `16G` | Memory per node: a whole number and `K`, `M`, `G` or `T` (no unit means `M`). Stored as megabytes, at least 1. |
| `--time T` | `24:00:00` | Wall time, `HH:MM:SS` or `D-HH:MM:SS`. Printed as hours:minutes:seconds (`1-12:00:00` becomes `36:00:00`). LSF gets `H:MM`, rounded up to the next minute. |
| `--partition P` | none | SLURM partition (`--partition`), PBS queue (`-q`) or LSF queue (`-q`). |
| `--name NAME` | `patternenhancer` | Job name, and the stem of the script and log files. |
| `--gres SPEC` | none | Raw GPU request that replaces `--gpus` in the directive, for example `gpu:a100:2` (SLURM), `ngpus=2` (PBS, one resource, no colon), `num=2:mode=exclusive_process` (LSF). It also switches on `--nv` for containers. |
| `--array N` | none | Array of N tasks, numbered `0` to `N-1`. `{task}` in the command is replaced by the number. |
| `--container IMAGE.sif` | none | Run `patternenhancer` inside `apptainer exec` (or `singularity exec`). |
| `--bind SRC[:DST]` | none | Folder to mount in the container. Repeat the option for several folders. |
| `--logs DIR` | `patternenhancer-jobs` | Folder for the saved script and for the scheduler logs. Created on a real submission. |
| `--dry-run` | off | Print the script, submit nothing. |

`--name` and `--partition` may contain letters, digits and `. : @ + - _`. `--gres` may contain letters, digits and `. : , = - _`
(on PBS also without the colon, because the colon is added in front of the text). `--logs` must not contain control characters, because a line break would end the scheduler directive.

`--config NAME` is short for `-- train --config NAME --output NAME`: the weight goes into a folder with the name of the recipe. For any
other option, write the whole command after `--`.

## What each backend writes

The same job, `--gpus 1 --cpus 8 --mem 32G --time 12:00:00 --partition gpuq --name run1 --array 3`, printed for every backend
. The command is
`infer --weight my-weight --input data/vol{task}.nii.gz --output out/vol{task}.nii.gz`.

### SLURM

```text
#!/bin/bash
#SBATCH --job-name=run1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32768M
#SBATCH --time=12:00:00
#SBATCH --output=/work/jobs/run1-%A_%a.out
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --array=0-2
set -euo pipefail
patternenhancer infer --weight my-weight --input data/vol"${SLURM_ARRAY_TASK_ID}".nii.gz --output out/vol"${SLURM_ARRAY_TASK_ID}".nii.gz
```

### PBS

```text
#!/bin/bash
#PBS -N run1
#PBS -l select=1:ncpus=8:mem=32768mb:ngpus=1
#PBS -l walltime=12:00:00
#PBS -o /work/jobs/run1.out
#PBS -j oe
#PBS -v PATH,VIRTUAL_ENV,HF_HOME,HF_HUB_OFFLINE,PATTERNENHANCER_WEIGHTS,PATTERNENHANCER_WEIGHTS_PATH,PATTERNENHANCER_CACHE
#PBS -q gpuq
#PBS -J 0-2
set -euo pipefail
cd "$PBS_O_WORKDIR"
patternenhancer infer --weight my-weight --input data/vol"${PBS_ARRAY_INDEX}".nii.gz --output out/vol"${PBS_ARRAY_INDEX}".nii.gz
```

### LSF

```text
#!/bin/bash
#BSUB -J run1[1-3]
#BSUB -n 8
#BSUB -R "span[ptile=8]"
#BSUB -R "rusage[mem=32768]"
#BSUB -W 12:00
#BSUB -o /work/jobs/run1-%J_%I.out
#BSUB -q gpuq
#BSUB -gpu "num=1"
set -euo pipefail
patternenhancer infer --weight my-weight --input data/vol"$((LSB_JOBINDEX - 1))".nii.gz --output out/vol"$((LSB_JOBINDEX - 1))".nii.gz
```

### bash

```text
#!/bin/bash
set -euo pipefail
for task in $(seq 0 2); do
  patternenhancer infer --weight my-weight --input data/vol"${task}".nii.gz --output out/vol"${task}".nii.gz
done
```

Points to know:

- **Directives for local bash** do not exist: `--gpus`, `--mem`, `--time`, `--partition` and the like are accepted and ignored.
- **Array numbering** is 0-based on every backend. LSF counts from 1, so the script subtracts 1 (`$((LSB_JOBINDEX - 1))`).
  The local backend runs the tasks one after the other, not in parallel.
- **Memory on LSF**: the number written is megabytes, but LSF reads `rusage[mem=...]` in the unit that the site configured
  (often MB). Check it with your administrator.
- **PBS** keeps one log file per job name (`run1.out`): the tasks of an array may write to the same name unless your site adds the
  index. PBS also passes on only the variables listed in `#PBS -v`. Other variables that you set (`TORCH_HOME`, `HF_TOKEN`,
  `PATTERNENHANCER_PSEUDONYM_KEY`) do not reach the job. See [configuration](../configuration.md). The script changes to `$PBS_O_WORKDIR`, the directory you
  submitted from, so relative paths work as they do on SLURM and LSF.
- **SLURM and LSF** pass on your whole environment by default (SLURM's `--export=ALL`). Relative paths are relative to the
  directory you submitted from.
- **Not supported**: account, QOS, dependencies, mail, exclusive nodes, requeue, constraints. To use them, print the script with
  `--dry-run > job.sh`, edit it and submit it yourself.

## Several GPUs and nodes

With `--gpus` above 1, or `--nodes` above 1, on SLURM the script starts the command with `srun`, with one task per GPU, because
Lightning reads the SLURM environment to find the other processes. It also exports `SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK`, since
`srun` from SLURM 22.05 on does not inherit `--cpus-per-task`:

```bash
patternenhancer launch --backend slurm --dry-run --logs jobs --gpus 4 --nodes 2 --gres gpu:a100:4 -- \
    train --config reconresnet-2d-varden1d30 --output my-weight
```

```text
#!/bin/bash
#SBATCH --job-name=patternenhancer
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --mem=16384M
#SBATCH --time=24:00:00
#SBATCH --output=/work/jobs/patternenhancer-%j.out
#SBATCH --gres=gpu:a100:4
set -euo pipefail
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
srun patternenhancer train --config reconresnet-2d-varden1d30 --output my-weight
```

`--cpus` and `--mem` are per node. `--gres` replaces the GPU count in the directive; the number of tasks still comes from
`--gpus`, so give both and make them agree, as above. A single GPU on one node runs without `srun`. On PBS and LSF only one node
is supported, and `--nodes 2` stops with an error. Training on several GPUs is a Lightning feature; see
[training](train.md) for the trainer options.

## Array jobs and `{task}`

`--array N` makes N tasks. The text `{task}` in the command, anywhere in any word, becomes the scheduler's task index, a number
from `0` to `N-1`. Use it to give each task its own input and output:

```bash
patternenhancer launch --backend local --logs jobs --name demo --array 2 -- list --modality ct --param fraction={task}
```

The saved script `jobs/demo-<time>.sh` is:

```text
#!/bin/bash
set -euo pipefail
for task in $(seq 0 1); do
  patternenhancer list --modality ct --param fraction="${task}"
done
```

Rules: `{task}` without `--array` is an error (`the command uses {task}: add --array N`). The index is a plain number without
leading zeros. If your files are called `vol00.nii.gz`, name them without padding, or run `launch` once per file in a shell loop.
Tasks of an array are independent jobs: give `infer` a different `--output` for each, or it refuses to overwrite
(see [inference](infer.md)).

## Containers

`--container image.sif` wraps the command in `apptainer exec` (or `singularity exec` if Apptainer is not installed). The
script finds the runtime when the job starts, so the node that runs the job needs it, not the login node:

```bash
patternenhancer launch --backend slurm --dry-run --logs jobs --gpus 1 --container my.sif --bind /data:/data --bind /out:/work -- \
    infer --weight /work/my-weight --input /data/x.nii.gz --output /work/x_out.nii.gz
```

```text
...
set -euo pipefail
RT=$(command -v apptainer || command -v singularity) || { echo "neither apptainer nor singularity found" >&2; exit 1; }
"$RT" exec --nv --bind /data:/data,/out:/work my.sif patternenhancer infer --weight /work/my-weight --input /data/x.nii.gz --output /work/x_out.nii.gz
```

- `--nv` (the NVIDIA GPU inside the container) is added when `--gpus` or `--gres` is set.
- Several `--bind` options are joined with commas into one `--bind` argument.
- The wrapper does not add `--containall`, `--cleanenv` or `--no-home`. With patient data, use the strict form given in the
  [patient data note](../patient-data.md) by running your own `apptainer exec` line instead.
- The `.sif` path and the bind paths are not checked. A wrong path appears as an error in the job log.
- Which image to use, what it contains and how to build it: [containers](../containers.md).

## Where things are written

| What | Where |
| --- | --- |
| The script that was submitted | `<logs>/<name>-<YYYYmmdd-HHMMSS>.sh`. It is kept, so it is a record of how the job was started. |
| SLURM log, one job | `<logs>/<name>-<jobid>.out` (standard output and error together) |
| SLURM log, array | `<logs>/<name>-<arrayjobid>_<task>.out` |
| PBS log | `<logs>/<name>.out` (output and error joined, `-j oe`) |
| LSF log | `<logs>/<name>-<jobid>.out`, array `<jobid>_<index>.out` |
| Local backend | Standard output of `launch` itself. |

The `--logs` folder is created by `launch`, because SLURM does not create the folder of its log file, and the job would
run without a log. Scheduler logs and training logs are separate: the logs, checkpoints and resolved configuration of a
training run are under `<output>/run/` (see [training](train.md)).

## Resuming

`launch` has no resume option and does not need one. `patternenhancer train` and `finetune` continue an interrupted run when
you run the **same command with the same `--output`**: they read `<output>/run/checkpoints/last.ckpt`. So after a wall-time kill
or a node failure, submit the same `launch` command again. If you change the config or the parent weight in between, the command
refuses to continue (`holds an interrupted run of something else`) and asks for another `--output`. A run that already finished is
refused with `already holds a finished weight`. `pcct` stages skip folders that already hold `model.safetensors`.

To fit a long training into a short wall time, submit the same command repeatedly, or chain jobs with the scheduler's own
dependency option on a script printed with `--dry-run`.

## Errors

| Message | Cause and fix |
| --- | --- |
| `nothing to run: give --config my.yaml, or a command after --` | No command. Write `-- <command>`. |
| `give either --config or a command after --, not both` | Use one of the two. |
| `the command uses {task}: add --array N` | `{task}` needs `--array`. |
| `--mem 'lots': use a number with K, M, G or T, for example 8G` | Wrong memory text. |
| `--time 'soon': use HH:MM:SS or D-HH:MM:SS` | Wrong time text. `90` or `1:30` are refused. |
| `--nodes > 1 is only supported on SLURM (Lightning reads the SLURM environment)` | Use one node on PBS and LSF. |
| `--name 'a;b': only letters, digits and . : @ + - _ are allowed` | Same rule for `--partition`. |
| `--gres 'x;y': only letters, digits and . : , = - _ are allowed` | Remove the other characters. |
| `--logs: control characters ... are not allowed` | Remove line breaks and control characters from the path. |
| `neither apptainer nor singularity found` (in the job log) | The compute node has no container runtime: load the module first, for example in a wrapper script. |

An error from `sbatch`, `qsub` or `bsub` itself (unknown partition, too much memory) is printed by that program, and `launch`
exits with its code. The saved script is still in the `--logs` folder.

See also: [configuration](../configuration.md) for the environment variables a job needs, [troubleshooting](../troubleshooting.md),
the browser form of this page (the Launcher section of the [GUI](gui.md)), and [every option](../cli-reference.md).
