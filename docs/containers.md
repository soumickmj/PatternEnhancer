# Containers

A container is one file with PatternEnhancer, Python, PyTorch and the CUDA libraries inside. You need only Apptainer or Singularity,
and an NVIDIA driver if you want to use a GPU. This page covers everything from getting an image to building your own.

There are two images. They run the same code in the same environment; only the weights differ. Both are for research use only.

| Image | Weights | Size (SIF) | Use it when |
| --- | --- | --- | --- |
| `full` | All inside, at `/opt/patternenhancer/weights`: every weight in the lock file, and the weights of other projects that `pretrained: true` uses (DRUNet, RAM, and the ImageNet networks of the perceptual losses). Downloads are switched off | 6.5 GB | The machine is offline, or must not go online |
| `slim` | None. Each weight is downloaded the first time it is used, checked against its hash and kept in a cache | 4.1 GB | You have internet and need a few weights, or bring your own |

The commands below say `apptainer`. `singularity` takes the same commands; they were tested with Apptainer 1.6, Singularity 3.8.5
and SingularityCE 3.10.3. On a cluster you may have to load it first, for example with `module load singularity`.

## Get an image

```bash
apptainer pull https://huggingface.co/soumickmj/PatternEnhancer-containers/resolve/main/patternenhancer-0.1.0-slim.sif
export PE=$PWD/patternenhancer-0.1.0-slim.sif
```

For the other image, write `full` instead of `slim`. The same page has `SHA256SUMS`: put it beside the image and run
`sha256sum -c --ignore-missing SHA256SUMS`. If the images are not online yet, [build them](#build).

## First steps

```bash
apptainer run $PE                        # no command: shows `patternenhancer list`
apptainer run $PE infer --help           # the options of a command
apptainer run-help $PE                   # a short help text about the image
```

Everything after the image is a PatternEnhancer command, so every example in this documentation works in the container: replace
`patternenhancer` with `apptainer run <options> $PE`.

## Files: what the container can see

By default Apptainer shows your home folder and the current folder to the container. Other folders must be bound:

| Option | Meaning |
| --- | --- |
| `--bind /host/folder:/inside` | Show a folder. Add `:ro` to make it read-only |
| `--pwd /work` | Folder to start in. Logs and checkpoints go there |
| `--nv` | Use the NVIDIA GPU of the host. Leave it out on a machine without one |
| `--env NAME=value` | Set a variable inside, for example `PATTERNENHANCER_WEIGHTS_PATH=/weights` |

Paths in the command are paths **inside** the container.

## Examples

Reconstruct an image:

```bash
apptainer run --nv --bind $PWD:/work --pwd /work $PE \
    infer --weight reconresnet/mri-recon-2d-varden1d30-ixit1hh --input scan.nii.gz --output results
```

Train on your own data. The weight is written to `my-weight` in your current folder:

```bash
apptainer run --nv --bind /path/to/volumes:/data:ro --bind $PWD:/work --pwd /work $PE \
    train --config reconresnet-2d-varden1d30 --output my-weight \
    --data.train='{type: slices, root: /data/train, crop: 256}' --data.val='{type: slices, root: /data/val, crop: 256}'
```

Use that weight:

```bash
apptainer run --nv --bind $PWD:/work --pwd /work $PE infer --weight my-weight --input scan.nii.gz --output results
```

Open the browser interface. It uses the network of the host, so open the printed address in a browser on the same machine, or use an
[SSH tunnel](guide/gui.md):

```bash
apptainer run --nv --bind $PWD:/work --pwd /work $PE gui --root /work
```

Run your own Python script, or a Python prompt, with the package available:

```bash
apptainer exec --nv --bind $PWD:/work --pwd /work $PE python my_script.py
```

Send a job to a cluster from a Python installation on the host. `launch` writes the Apptainer command into the job script:

```bash
patternenhancer launch --gpus 1 --container $PE --bind $PWD:/work -- infer --weight /work/my-weight --input /work/scan.nii.gz --output /work/results
```

Without a Python installation on the host, put one of the `apptainer run` lines above into your own job script.

## The cache of the slim image

The cache is `~/.cache/patternenhancer` in your home folder: nothing to set. Use another folder if your home folder is small, or if you
run with `--containall` or `--no-home`:

```bash
mkdir -p /big/disk/pe-cache
apptainer run --nv --bind /big/disk/pe-cache:/cache --env PATTERNENHANCER_CACHE=/cache --bind $PWD:/work --pwd /work $PE \
    infer --weight reconresnet/mri-recon-2d-varden1d30-ixit1hh --input scan.nii.gz --output results
```

The second run finds the weight there and needs no internet. If the compute nodes of your cluster have no internet, run the
command once on a node that has it, or use `full`.

Some Hugging Face repositories ask you to accept terms. Do that on their page, then add `--env HF_TOKEN=<your token>`.

## Your own weights in the full image

Bind the folder and name it. Your weights are then found in addition to the ones in the image:

```bash
apptainer run --nv --bind /path/to/weights:/weights:ro --env PATTERNENHANCER_WEIGHTS_PATH=/weights $PE list
```

## Patient data

Isolate the container from your home folder and your environment, and bind the input read-only. The options and the reasons are in
[patient data](patient-data.md#apptainer).

## Problems

| Message | Cause and solution |
| --- | --- |
| `... is not in this image and downloads are off` | The weight is not part of the full image. Use the slim image or bind the weight |
| `cannot write to ...: set PATTERNENHANCER_CACHE ...` | The cache folder is read-only or full. See [the cache](#the-cache-of-the-slim-image) |
| `huggingface.co cannot be reached` | No internet. Run once where there is some, or use `full` |
| `No such file or directory` for a file that exists | The folder is not bound, or the path is the one of the host |
| `no space left on device` while starting | This Singularity unpacks the image into `/tmp`. Set `SINGULARITY_TMPDIR` (or `APPTAINER_TMPDIR`) to a folder with at least twice the size of the image |
| `torch.cuda.is_available()` is `False` | `--nv` is missing, or the NVIDIA driver of the host is too old for CUDA 12.6 |

More in [troubleshooting](troubleshooting.md).

## Docker

`containers/Dockerfile` has the same two targets. It has not been built yet: no Docker was available. There is no ready-made Docker
image.

```bash
containers/build.sh slim          # where Docker is installed, this uses it
docker run --gpus all --user $(id -u):$(id -g) -v /big/disk/pe-cache:/cache -v $PWD:/work patternenhancer:0.1.0-slim \
    infer --weight reconresnet/mri-recon-2d-varden1d30-ixit1hh --input scan.nii.gz --output results
```

Bind a folder on `/cache`. Without it, the downloads are lost with the container.

## Build

From the root of a clean copy of the repository. You need `uv`, and either Docker or Apptainer:

```bash
containers/build.sh slim                                  # writes dist/patternenhancer-<version>-slim.sif
patternenhancer weights fetch weights                     # 2.6 GB, needed for the full image only
containers/build.sh full
```

Without root rights, and where user namespaces are on, write `SIF_BUILD_FLAGS=--fakeroot containers/build.sh slim`. The build needs
about 20 GB of temporary space: set `APPTAINER_TMPDIR` if `/tmp` is small. Every Python package is pinned and checked against its hash
(`containers/requirements.lock`), and every weight is checked against the lock file.

A SIF file keeps its recipe, with every path in it (`apptainer inspect --deffile <image>` shows it). Use relative paths, as
`build.sh` does, if you want to share it.

## Publish

`containers/release.sh` prints every step and uploads nothing unless you add `--push`. By hand, without Docker:

1. Put both SIF files, `SHA256SUMS`, `LICENSE` and a `README.md` that states the licences into one folder.
2. `hf upload <user>/<repository> <folder> . --private`. Look at the page, then make it public in its settings.
3. Try `apptainer pull https://huggingface.co/<user>/<repository>/resolve/main/<file>` from a machine without your login.
4. For a DOI, upload the same files to a Zenodo record. You cannot delete a published record yourself.

## Licences in the image

The code is Apache-2.0. Each weight has the licence on its own card ([licensing](licensing.md)); one weight in the `full` image, trained on
CHAOS, does not allow commercial use. Both images include the ASTRA Toolbox 2.5.0 (GPLv3) for cone-beam CT. The location of its source
code is in `/opt/patternenhancer/docs/ASTRA-NOTICE.md` in the image, beside `LICENSE` and `NOTICE`. Telemetry of Gradio and Hugging Face is
switched off.

## The legacy target

The Dockerfile has a third target, `legacy`, with the old PyTorch and Lightning versions. It is an untested recipe for regenerating the
reference outputs of the original repositories, not for work.
