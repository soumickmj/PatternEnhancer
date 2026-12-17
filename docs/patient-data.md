# Patient data

Research use only. Not a medical device, not legal advice, and it does not replace an impact assessment. These are technical
facts for whoever is responsible for the data.

## Run offline

The software has no telemetry and uploads nothing. Only downloading a weight (`pretrained: true`, or a weight from the Hugging Face
Hub) uses the network. Put the weights into the image or into a folder listed in `PATTERNENHANCER_WEIGHTS_PATH`, then set
`export HF_HUB_OFFLINE=1`: such a request then fails, also for the ImageNet weights of the perceptual losses.

## Apptainer

Start every command with

```bash
apptainer exec --nv --containall --cleanenv --no-home --workdir $WORK/tmp \
  --bind /path/to/dicom:/data:ro --bind $WORK:/work --pwd /work <image>.sif patternenhancer ...
```

Without `--containall --cleanenv --no-home` Apptainer mounts your home folder and the current folder read-write and passes your
environment, tokens included, into the container. Make `$WORK/tmp` first: with `--containall` alone `/tmp` is a few megabytes of
memory. The DICOM input is mounted read-only (`:ro`); outputs are refused inside the folder of the input series and existing
files are never overwritten. With Docker, use `--user $(id -u):$(id -g)` and `-v /path/to/dicom:/data:ro`.

## Pseudonyms

`patternenhancer cohort audit --links` names every series by a pseudonym. Without `PATTERNENHANCER_PSEUDONYM_KEY` it is an unsalted SHA-256
hash of the patient ID: anybody with a list of possible IDs can compute and match it. With the variable set (pass it in with
`--env`) it is an HMAC under that secret; keep the secret apart from the results. A series without PatientID gets a pseudonym of
its study and is reported in `audit.csv`; `cohort split` refuses it until its `patient` is written by hand. Pseudonyms are not
anonymous: treat everything that contains them as personal data.

## `--deidentify`

`patternenhancer infer --deidentify` (`deidentify=True` in `io.write`) empties direct identifiers: patient, physician, institution,
descriptions, comments, procedure steps, other patient IDs, private tags, and every person name, date and time at any depth of
the header. It is a subset of the DICOM basic profile. It does **not** remove UIDs, and does not find text burnt into the images:
if `BurnedInAnnotation` is not `NO` a warning is given and `PatientIdentityRemoved` is `NO`. It is not sufficient on its own for
release. Without the option the derived series keeps **all** header data of the input.

## What is written, and where

| Output | Personal data in it |
| --- | --- |
| `audit.csv` | Pseudonyms of patient and series; scanner, kernel, geometry, contrast. Values are copied from the headers: check them for free text |
| `folders-CONFIDENTIAL.csv` and `series/` (links) | The key from pseudonym to original folder (mode 0600, in a folder of mode 0700). Keep apart from the other results |
| `<output>.gui/` (GUI) | `gui_command.txt`, `gui.log` and the job scripts of the jobs started from the page: **input paths**, which may carry names. Beside the output, never in it; delete before sharing |
| `assignment.csv`, `splits.csv`, `per_series.csv` | What you wrote into the cohort table, and folder names. Use the pseudonymised folders, not folders named after patients |
| Derived DICOM series | **All patient data of the input series** unless `--deidentify` is used |
| Weight folders | No images and no file names; counts and the name of the data folder are on the card. A network can in principle remember training data |
| Checkpoints and logs (`run/`) | Paths of the data folders |

Images, audit files and logs contain personal data or paths to them and must not be committed or uploaded. Weights trained on
patient data stay where the data are until the people responsible for data protection and ethics have approved their release in
writing.

## The GUI login

`patternenhancer gui` prints a random login at every start. Whoever has it works with the owner's rights: the folders given with
`--root` limit what the page itself reads and writes, but the jobs it starts are ordinary `patternenhancer` commands, LightningCLI accepts
any option and any YAML file, and so a user with the login can make a job read or write anywhere the owner can. Treat the login
like a shell.

## Status

Outputs are marked `DERIVED` and "AI-processed, research use only". Keep them away from clinical reading lists. Legal basis,
retention period, who holds the key file and whether an impact assessment is needed are for the data controller to settle.
