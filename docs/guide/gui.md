# The browser interface: `patternenhancer gui`

`patternenhancer gui` starts a small web page on your own computer. With it you find a weight or a recipe for your data, fill in a form
that builds the right `patternenhancer` command, run it (here, or through a scheduler with [`launch`](launch.md)), watch its log, preview a
simulation, edit and check a recipe, and look at slices of an input, an output and a reference with metrics. It adds no feature of its own: every
button builds a normal command line, shows it to you, and runs it. You can copy the line and repeat it by hand. Research use only. Not a
medical device.

!!! warning
    **The login is a shell login.** Whoever knows the password acts with your rights. The folders given with `--root` limit what the
    page itself reads and writes, **not** what the jobs it starts can do. Read [Security](#security) before you start it on a shared
    machine.

## Start it

The GUI needs the extra `gui` (Gradio 6 or later):

```bash
pip install -e ".[gui]"          # from a source checkout, see the install page
patternenhancer gui --root data --root results --port 7860
```

```text
login: user patternenhancer, password <random text>
Whoever has it acts with your rights: the roots limit what the GUI itself reads and writes, not the jobs it starts (extra options and YAML files can point anywhere you can write).
* Running on local URL:  http://127.0.0.1:7860
```

Open the address in a browser, and log in with the user `patternenhancer` and the printed password. The password is new at every start.
Stop the server with Ctrl+C.

| Option | Default | Meaning |
| --- | --- | --- |
| `--root DIR` | the current folder | A folder the page may read and write. Repeat the option for several. Each must exist (`--root X is not a folder`). Relative paths typed into the page start at the **first** root. |
| `--port N` | `7860` | TCP port. |
| `--host ADDRESS` | `127.0.0.1` | Address to listen on. Anything but `127.0.0.1`, `localhost` or `::1` prints a warning (below). |

If `gradio` is not installed the command stops with `...: the GUI needs the extra gui (pip install patternenhancer[gui])`.

### Use it from another computer

Keep the default `--host 127.0.0.1` and use an SSH tunnel from your own machine. The GUI then never listens on the network, and the
login travels inside the encrypted connection:

```bash
# on the cluster login node or workstation
patternenhancer gui --root /scratch/me/project --port 7860

# on your laptop, in another terminal (replace the host name)
ssh -L 7860:127.0.0.1:7860 me@cluster.example.org
```

Then browse to `http://127.0.0.1:7860` on the laptop. If the GUI runs on a compute node that you reach through a login node, start it
there with the default host and jump through the login node (this form was not tested here; it needs an SSH server that allows it):
`ssh -L 7860:127.0.0.1:7860 -J me@login.example.org me@<node name>`.

Do not use `--host 0.0.0.0` to avoid the tunnel: the GUI is then reachable from the whole network and the login travels as plain text.
With `--host` other than local the command prints:

```text
warning: 0.0.0.0 is not local; the login travels unencrypted: use an SSH tunnel on a shared network
```

On a node of a shared cluster, any other user can try to connect to your port. The random password is what stops them, and nothing
else does.

## The page

The page has five tabs. Under them, shared by all tabs, are the **command line** that was last built or started (a box you can copy), the
**log** of the job (it refreshes every second) and the button **Cancel the running job**. At the top: the notice
"Research use only. Not a medical device" and the list of roots.

### Find

Asks the registry the same question as [`patternenhancer list`](../cli-reference.md): which weights, recipes and architectures fit a setting?

| Field | Values | Meaning |
| --- | --- | --- |
| `modality`, `task`, `dim`, `sampling`, `domain`, `dtype`, `coils`, `pattern` | the allowed values of each axis of a [setting](../concepts.md) | Leave empty for "any". |
| parameters | one `KEY=VALUE` per line, for example `fraction=0.3` | Setting parameters. The value is read as YAML. |

**Find** fills four tables: *Ready weights (infer)*, *Fine-tunable weights, nearest first* (with the distance), *Recipes (train)* and
*Possible, untested architectures*. The box under the button shows the equivalent command (`patternenhancer list --modality mri --task recon --param fraction=0.3`).
Choose a name in *Details of* to see its card (a weight), its head (a recipe) or its capabilities (an architecture) as JSON.

The setting you chose here also goes into the command built on the **Run** tab for `infer`, where it is a safety check: `infer` refuses a weight
that was trained for another setting.

### Run

Builds and runs `infer`, `finetune` or `train`.

| Field | Used by | Meaning |
| --- | --- | --- |
| `action` | all | `infer`, `finetune` or `train`. |
| input files or DICOM folders | `infer` | One path per line. At least one. Must exist, inside a root. |
| weight id, or weight folder | `infer`, `finetune` | Choose an id from the list, or type the path of a weight folder inside a root. |
| recipe or YAML file | `finetune`, `train` | A recipe name, or a YAML file inside a root. |
| output | all | Output folder (for `infer` with one input, a file name is also fine). Must be inside a root and may not exist yet. |
| fine-tuning method | `finetune` | `full`, `partial`, `norm`, `lora`, `dora`, `ia3`, `loha`, `lokr`, `oft` or `self-supervised`. Default `full`. See [fine-tuning](finetune.md). |
| rank | `finetune` | Rank of `lora` and relatives. `0` means the default. |
| device | `infer` | `cuda`, `cpu`, or empty for automatic. |
| extra options | `train`, `finetune` | Options as `--key=value`, for example `--trainer.max_epochs=1`. Anything else is refused (see below). |
| *Pick files on the server* | | A file browser under the first root. What you select is written into the input box. |
| *Launcher* | | Used only by the two scheduler buttons. See below. |

The four buttons:

| Button | What it does |
| --- | --- |
| **Show command** | Only builds the command and shows it. Nothing runs. |
| **Dry-run job script** | Runs `patternenhancer launch --dry-run ...` and shows the job script it would submit. Nothing is submitted. |
| **Run here** | Starts the command as a background process on the machine that runs the GUI. |
| **Send to SLURM** | Wraps the command in `patternenhancer launch` and submits it. The button name says SLURM, but the **backend chosen in the Launcher** (`slurm`, `pbs`, `lsf`, `local` or `auto`) is used. |

The *Launcher* fields are `backend` (default `slurm`), `GPUs` (1), `CPUs` (4), `time` (`24:00:00`), `memory` (`16G`), `partition`, `job name` and
`container image (.sif)`, with the meaning given on the [launch page](launch.md).

What each action builds (the paths shortened to the root; every one of them was built by the GUI code):

```text
infer     patternenhancer infer --weight reconresnet/mri-recon-2d-varden1d30-ixit1hh --input <root>/in.nii.gz --output <root>/results/out.nii.gz --modality mri --param fraction=0.3
finetune  patternenhancer finetune --weight reconresnet/mri-recon-2d-varden1d30-ixit1hh --config reconresnet-2d-varden1d30 --method lora --output <root>/ft --rank 4 --trainer.max_epochs=1
train     patternenhancer train --config reconresnet-2d-varden1d30 --output <root>/tr
launch    patternenhancer launch --backend slurm --gpus 1 --cpus 4 --time 24:00:00 --mem 16G --name j1 --logs <root>/<output>.gui/jobs --partition gpu --dry-run -- <the command above>
```

Note that the setting axes of the Find tab are added to `infer` only. The script and the log of a scheduler job go to `<output>.gui/jobs`.

**Dry-run job script** for a `train` form (backend `slurm`, 1 GPU, 4 CPUs, 2 hours, partition `gpu`, job name `gui-train`, extra options `--trainer.max_epochs=1`):

```text
#!/bin/bash
#SBATCH --job-name=gui-train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16384M
#SBATCH --time=2:00:00
#SBATCH --output=<root>/tr1.gui/jobs/gui-train-%j.out
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
set -euo pipefail
patternenhancer train --config reconresnet-2d-varden1d30 --output <root>/tr1 --trainer.max_epochs=1
```

#### Safety checks of the form

- Every path is resolved (symbolic links and `..` included) and must lie inside a root, otherwise the button stops with
  `<path> is outside the allowed folders: <roots>`. Control characters in a path are refused.
- The arguments are passed to the program as a list, never through a shell: a name with spaces, quotes or `$` stays one argument.
- *extra options* must each look like `--key=value` (`--trainer.max_epochs=1`). `; rm -rf /` is refused with `';': write extra options as --key=value`.
- Only one job runs at a time. A second start stops with `a job is already running: cancel it first`.

These checks keep the **form** honest. They do not make the jobs safe: see [Security](#security).

### The job and its log

A started job runs in the background in its own process group. The log box shows `[running]` or `[finished, exit code N]`, followed by the last
20 000 characters of the output of **this** job. **Cancel the running job** sends it a termination signal (an exit code of `-15` follows).

Beside the output folder, never inside it, the GUI writes the folder `<output>.gui/`:

| File | Content |
| --- | --- |
| `gui.log` | Everything the job printed, appended to if you start another job with the same output name. |
| `gui_command.txt` | For every job: a line with the time, the version of PatternEnhancer and of Python, then the command, then (as comments) the whole recipe it used. This is the record of how an output was made. |

Both files contain the **paths** of your inputs, which may contain names. Delete them before you share results (see the
[patient data note](../patient-data.md)). Closing the browser does not stop a job. A job runs in its own session, so stopping the GUI with Ctrl+C is not expected to stop it (not tested): cancel it first.

### Simulate

Preview and run [`patternenhancer simulate`](simulate.md).

| Field | Meaning |
| --- | --- |
| recipe or YAML file | A recipe with a `model.physics`. |
| input files or folders | One per line. The **first** is used for the preview. |
| use the phantom for the preview | Uses a synthetic phantom instead of a file. |
| slice, seed (default 1701), simulations per volume (default 1) | The slice shown, and the options `--seed` and `--count` of the command. |
| output folder for the whole set | Must be new. |

**Preview one slice** draws four panels: ground truth `x`, the mask (or the measurement `y`), the starting image `x0`, and `|x0 - x|`.
It uses the same simulator and seeds as the command, for 2D recipes only (`the preview is for 2D recipes; run the whole set to see the others`).
**Simulate the whole set** starts `patternenhancer simulate --config C --input ... --output OUT --seed S --count N` as a job.

### Configure

Edit and check a recipe before a run.

1. Choose a recipe in *start from a recipe*: its YAML appears in the editor, and the three main fields (`trainer.max_epochs`, `model.lr`,
   `data.batch_size`) are filled in.
2. Change the YAML by hand, or change the three fields and press **Apply fields to the YAML**. Applying rewrites the whole YAML: key order is
   kept, but **comments are lost**.
3. **Validate** runs `patternenhancer train --config <temporary file> --output <temporary> --print_config`, so Lightning reads the recipe and
   checks every option. The answer is `valid`, or `invalid:` and the last 12 lines of the error. It starts a full `patternenhancer` process, so it takes
   a few seconds up to a minute or two on a slow file system.
4. **Save** writes the YAML to the path you give, inside a root, with the ending `.yaml` or `.yml`. An existing file is only replaced if
   you tick *overwrite*. A line `patternenhancer train --config <file> --output NEW_WEIGHT_FOLDER` is shown, and also appended to `gui_command.txt` next to the file.

### View

Look at an input, an output and a reference.

| Field | Meaning |
| --- | --- |
| input, output, reference (optional) | Paths of volumes in any format that the reader knows: NIfTI, DICOM folder, `.npy`, `.mat`, `.h5` ... Inside a root. |
| axis | `0`, `1` or `2`: the axis to cut along. |
| slice | A slider, set by **Load** to the middle slice of the smallest volume. Releasing it redraws the slice. |
| window level, window width | Grey window. Width `0` means automatic (the minimum and maximum of the shown slices). For CT in HU try `400` and `40`. Press Enter in the field to apply. |

**Load** reads the volumes and shows their shapes. Complex data are shown as magnitude, and for a 4D array the first channel is shown. A difference
panel is added: `input - reference` and `output - reference` if there is a reference, else `output - input`. With a reference of the same slice shape, the
metrics PSNR, SSIM, RMSE and NRMSE of the input and of the output against the reference are given **on the shown slice only**, with the data range of the
reference volume (not the numbers of a whole-volume [evaluation](evaluate.md)). A volume of another shape gives
`shape differs from the reference: no metrics`. The last eight loaded volumes are kept in memory.

Example (synthetic arrays: reference `r`, output `r + 0.1`, input `r + 0.5`; slice 2 of axis 0):

```text
"input":  {"psnr": 6.02, "ssim": 0.797, "rmse": 0.500, "nrmse": 0.5003, "data_range": 0.9994, "on": "this slice"}
"output": {"psnr": 19.99, "ssim": 0.983, "rmse": 0.100, "nrmse": 0.1001, "data_range": 0.9994, "on": "this slice"}
```

## Drive it from Python or HTTP

The functions that the buttons use have names, so the page can be called from a script with `gradio_client`. This is the way to test
the page or to build the same commands in a notebook. The names are `/find`, `/details`, `/apply_form`, `/validate`, `/save_config`, `/load`, `/view`
and `/preview`. The buttons that start jobs (`Run here`, `Send to SLURM`, `Show command`, `Dry-run`, `Simulate the whole set`, `Cancel`) are not in the
API: use [`patternenhancer`](../cli-reference.md) itself for that.

```python
from gradio_client import Client

client = Client("http://127.0.0.1:7860", auth=("patternenhancer", "<the printed password>"))
axes = [None] * 8                                         # modality, task, dim, sampling, domain, dtype, coils, pattern
axes[0], axes[1] = "mri", "recon"
ready, near, recipes, possible, command, pick = client.predict(*axes, "fraction=0.3", api_name="/find")
print(command)
print(recipes["data"][:3])
print(client.predict("reconresnet-2d-varden1d30", api_name="/details")["status"])
print(client.predict("mine2.yaml", "trainer: {max_epochs: 3}\n", False, api_name="/save_config"))
```

```text
patternenhancer list --modality mri --task recon --param fraction=0.3
[['ksp-reconresnet-paper', 'reproduces-paper', 'ksp-reconresnet'], ['reconresnet-paper-varden1d', 'reproduces-paper', 'reconresnet'], ['reconresnet-2d-varden1d30', 'tested', 'reconresnet']]
tested
saved <root>/mine2.yaml
patternenhancer train --config <root>/mine2.yaml --output NEW_WEIGHT_FOLDER
```

Without the login the server answers `401` to every call, and a wrong password gets `400`.

Errors inside a callback come back as an exception with the message of the page, for example
`<root>/mine.yaml exists: choose another name or tick overwrite` or `<path> is outside the allowed folders: <roots>`.

## Security

- `patternenhancer gui` always asks for a login: the user is `patternenhancer`, the password is made at every start from 16 random bytes and printed
  in the terminal. Nothing else is stored.
- The login is **equal to a shell as you**. The page can start `train`, `finetune` and `simulate` with LightningCLI options and YAML files, and these
  can read or write anywhere you can. The `--root` folders limit the paths of the form fields and the file server of the page (it serves only files under
  the roots: after login, a file under a root is served, and `/gradio_api/file=/etc/passwd` answers `403`). They do not limit a job.
- The default `--host 127.0.0.1` keeps the page off the network. Use an SSH tunnel for remote work. Do not use `--host 0.0.0.0` on a shared
  network: the login is not encrypted (plain HTTP).
- No telemetry: the GUI sets `GRADIO_ANALYTICS_ENABLED=False` and `share=False` (no public Gradio link) and does not start a Gradio MCP server.
- Do not keep a GUI running unattended. Stop it (Ctrl+C) when you have finished.
- A GUI on data of real people needs the same care as a shell on them: see the [patient data note](../patient-data.md).

## The public demo

The folder `Viewscreen/space/` is a **separate**, tiny app made for a public Hugging Face Space (`app.py`, `requirements.txt`, `README.md`). It is not
`patternenhancer gui`. It shows undersampled 2D MRI reconstruction of a **synthetic phantom** with only `numpy`: you choose the fraction of k-space
lines kept (0.1 to 0.6), the noise (0 to 0.3) and a seed, press **Reconstruct**, and see the ground truth, the sampling lines, the zero-filled
image and a classical total-variation reconstruction, each with its PSNR in dB. It runs **no trained network**, has **no upload field**, keeps nothing and uses no
patient data. Locally: `pip install "gradio>=6,<7" numpy matplotlib`, then `python Viewscreen/space/app.py` from a copy of the repository.

Checked here by calling its function: with 30 % of the lines, noise 0.05 and seed 1 the titles were `zero-filled, PSNR 25.2 dB` and
`TV baseline, PSNR 28.9 dB`; with 15 %, noise 0.1 and seed 2: `24.2 dB` and `24.5 dB`. These numbers describe the synthetic phantom and a
simple baseline only.

## Limits

- One job at a time per GUI process. The job state lives in the process: restarting the GUI forgets which job was running (the files
  stay).
- The *Find* tab, the previews and `Validate` import the whole framework in the GUI process or start a new one, so the first click can take
  a while.
- `View` shows single slices and is not an evaluation. Use [`evaluate`](evaluate.md) for numbers over a whole volume or a cohort.
- The GUI never installs or downloads anything by itself. A weight that is not on disk is fetched by the `infer` job, so the job needs
  the network or an offline setup ([configuration](../configuration.md#offline-mode)).
- Only the commands `infer`, `finetune`, `train` and `simulate` can be started from the page. For `evaluate`, `explain`, `cohort`, `pcct`,
  `chain` and `weights` use the command line.

See also [`launch`](launch.md), [configuration](../configuration.md), [troubleshooting](../troubleshooting.md).
