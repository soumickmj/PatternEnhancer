# Weights

A weight is a folder with `model.safetensors`, `config.json` and a `README.md` that holds the [card](cards.md).

## Where weights are found

`patternenhancer list`, `infer`, `finetune` and the other commands resolve a weight id from these sources. A local copy always wins
over the lock file entry with the same id.

| Order | Source | Set with |
| --- | --- | --- |
| 1 | The weights baked into a container image | `PATTERNENHANCER_WEIGHTS` (one folder; the images set it to `/opt/patternenhancer/weights`) |
| 2 | Site-local folders, for example private weights | `PATTERNENHANCER_WEIGHTS_PATH`, folders separated by `:` |
| 3 | The download cache | `PATTERNENHANCER_CACHE` (default `~/.cache/patternenhancer`), subfolder `weights` |
| 4 | The lock file, which points to a Hugging Face repository | `Cargo/weights.lock.json` in the package |

The scan looks for `model.safetensors` below each folder (any depth). You can also pass a folder path or an
`hf://<repo>@<revision>` address as the weight. An id may end in `@` and the start of the hash (6 hex digits or more) to pick one version.
When several folders hold different weights under one id, the last source in the table wins and a warning names the others. A folder
without a weight card, such as another project's repository, is skipped with a message.

## The lock file

Each entry names the original public Hugging Face repository (the `soumickmj/NCC1701_*` repositories of the earlier project),
the exact revision, and the SHA-256 of the **converted** file. On first use the repository is downloaded and converted to the
`safetensors` layout (`Transporter/legacy_hub.py`), the hash is checked, and the result is stored in the cache. A mismatch is an
error. The [model zoo](model-zoo.md) lists every entry.

With `PATTERNENHANCER_CACHE` set, the weights of other projects (`pretrained: true`) are stored there too, unless `HF_HOME`,
`HF_HUB_CACHE` or `TORCH_HOME` say otherwise. For a repository whose owner asks you to accept terms, do that on its page while
logged in and set `HF_TOKEN`.

The old repositories are not changed by this. The converted files are new files in your cache.

## Offline use

- `HF_HUB_OFFLINE=1` stops all downloads. A weight that is not on disk then gives an error that names it.
- `patternenhancer weights fetch <folder>` copies every weight of the lock file into a folder, verified. That is 2.6 GB. Put the folder on the offline machine and add
  it to `PATTERNENHANCER_WEIGHTS_PATH`.
- `patternenhancer weights fetch` also writes `third-party/`: the DRUNet and RAM weights of DeepInverse and the two ImageNet networks of
  the perceptual losses, which `pretrained: true` uses. Set `HF_HUB_CACHE=<folder>/third-party/hub` and
  `TORCH_HOME=<folder>/third-party/torch` to use them offline. The lock file lists them with their hashes under `third_party`.
- The `full` [container image](containers.md) has all of this inside and set up.

## Commands

| Command | What it does |
| --- | --- |
| `patternenhancer weights verify` | Hashes every local weight against its card and the lock file; exit status 1 if one is wrong |
| `patternenhancer weights fetch <folder>` | Copies the locked weights into a folder, verified |
| `patternenhancer weights add <checkpoint> --arch ... --recipe ... --id ... --data ... --licence ...` | Converts a Lightning, `.pth.tar` or `safetensors` checkpoint, runs it once, writes the card, and installs it only then |
| `patternenhancer weights lock` | Writes the lock file from a weights folder |
| `patternenhancer weights push <id or folder> --repo <org/name>` | Lists what would be uploaded to the Hugging Face Hub, with the licence and any local paths in the files. Only `--push` uploads, to a repository that is created private |
| `patternenhancer lineage <weight>` | Prints the parents of a weight |

Output of `patternenhancer weights verify` (last lines):

```text
reconresnet/mri-recon-2d-varden2d05-ds6mra  ok
reconresnet/mri-recon-2d-varden2d05-ixit1hhguys-bet  ok
reconresnet/mri-recon-2d-varden2d10-ds6mra  ok
reconresnet/mri-recon-2d-varden2d10-ixit1hhguys-bet  ok
unet3d/mri-sr-3d-centre6p25-chaos  ok
```

## Licences

A weight has the terms of its training data, not the licence of the code: CC BY-SA 4.0 for the 21 IXI weights, CC BY-NC-SA 4.0
for the CHAOS weight, Apache-2.0 for the 5 DS6 weights. See [licensing](licensing.md).
