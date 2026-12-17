"""Plain helpers of the GUI: safe paths, `patternenhancer` command lines, one background job, and the record next to its output.

The GUI never reconstructs anything: it builds argument lists for `python -m patternenhancer.Bridge.cli` (never shell strings)
and reads files.
"""
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import patternenhancer
from patternenhancer.Bridge.Registry.setting import AXES

AXIS_NAMES = (*AXES, "pattern")
EXTRA = re.compile(r"--[\w.]+(=.*)?", re.S)
JOB = {}  # the one job this GUI started: proc, log, offset


def safe_path(roots, text, exist=True):
    """`text` resolved (symlinks and `..` included) and checked to lie inside one of `roots`; relative paths start at the first."""
    if not str(text).strip():
        raise ValueError("an empty path")
    if re.search(r"[\x00-\x1f\x7f]", str(text)):
        raise ValueError("control characters in a path")
    path = Path(str(text)).expanduser()
    path = (path if path.is_absolute() else roots[0] / path).resolve()
    if not any(path.is_relative_to(r) for r in roots):
        raise PermissionError(f"{path} is outside the allowed folders: {', '.join(map(str, roots))}")
    if exist and not path.exists():
        raise FileNotFoundError(path)
    return path


def lines(text):
    return [t.strip() for t in (text or "").splitlines() if t.strip()]


def setting_args(values):
    """`values`: axis -> choice (empty = any) and `params`, one KEY=VALUE per line."""
    argv = [x for a in AXIS_NAMES if values.get(a) for x in (f"--{a}", values[a])]
    for line in lines(values.get("params")):
        if "=" not in line:
            raise ValueError(f"{line!r} is not KEY=VALUE")
        argv += ["--param", line]
    return argv


def weight_arg(roots, text):
    """A weight id of the registry, or a weight folder inside the roots."""
    from patternenhancer.Bridge.Registry import weight_cards

    return text if text in weight_cards() else str(safe_path(roots, text))


def config_arg(roots, text):
    """A recipe name, or a YAML file inside the roots."""
    from patternenhancer.Bridge.Registry import recipes

    return text if text in recipes() else str(safe_path(roots, text))


def extra_args(text):
    out = shlex.split(text or "")
    if bad := [a for a in out if not EXTRA.fullmatch(a)]:
        raise ValueError(f"{bad[0]!r}: write extra options as --key=value")
    return out


def build_run(roots, f):
    """Argument list (after `patternenhancer`) of the Run tab's form `f`; the output folder is checked as well."""
    out = safe_path(roots, f["output"], exist=False)
    if f["action"] == "infer":
        files = [str(safe_path(roots, p)) for p in lines(f["inputs"])]
        if not files:
            raise ValueError("give at least one input file or DICOM folder")
        argv = ["infer", "--weight", weight_arg(roots, f["weight"]), "--input", *files, "--output", str(out)]
        argv += ["--device", f["device"]] if f["device"] else []
        return argv + setting_args(f), out
    config = config_arg(roots, f["config"])
    if f["action"] == "finetune":
        argv = ["finetune", "--weight", weight_arg(roots, f["weight"]), "--config", config, "--method", f["method"],
                "--output", str(out)]
        argv += ["--rank", str(int(f["rank"]))] if f["rank"] else []
    else:
        argv = ["train", "--config", config, "--output", str(out)]
    return argv + extra_args(f["extra"]), out


def build_simulate(roots, config, inputs, output, seed, count):
    files = [str(safe_path(roots, p)) for p in lines(inputs)]
    if not files:
        raise ValueError("give at least one input file or folder")
    out = safe_path(roots, output, exist=False)
    return ["simulate", "--config", config_arg(roots, config), "--input", *files, "--output", str(out),
            "--seed", str(int(seed)), "--count", str(int(count))], out


def wrap_launch(roots, f, argv, out, dry=False):
    """`patternenhancer launch ...` around the command `argv`; its script and scheduler logs go into
    <out>.gui/jobs, because `out` can be a file and the command itself has to make it."""
    opts = ["launch", "--backend", f["backend"], "--gpus", str(int(f["gpus"])), "--cpus", str(int(f["cpus"])),
            "--time", f["time"], "--mem", f["mem"], "--name", f["name"], "--logs", str(out.with_name(out.name + ".gui") / "jobs")]
    opts += ["--partition", f["partition"]] if f["partition"] else []
    opts += ["--container", str(safe_path(roots, f["container"]))] if f["container"] else []
    return [*opts, *(["--dry-run"] if dry else []), "--", *argv]


def command_line(argv):
    """What to type: copyable, quoted for a shell."""
    return shlex.join(["patternenhancer", *argv])


def python_command(argv):
    return [sys.executable, "-m", "patternenhancer.Bridge.cli", *argv]


def capture(argv, timeout=120):
    done = subprocess.run(python_command(argv), capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    return done.returncode, done.stdout, done.stderr


def record(folder, argv, config=""):
    """Append the command (and the config it used) to <folder>/gui_command.txt, next to the output it makes."""
    folder.mkdir(parents=True, exist_ok=True)
    text = f"# {time.strftime('%Y-%m-%d %H:%M:%S')}  patternenhancer {patternenhancer.__version__}  python {sys.version.split()[0]}\n"
    text += command_line(argv) + "\n"
    if config:
        text += "# config used:\n" + "".join(f"#   {line}\n" for line in config.splitlines())
    with open(folder / "gui_command.txt", "a") as f:
        f.write(text + "\n")


def config_text(argv):
    """The recipe a command uses, to be recorded with it."""
    if "--config" not in argv:
        return ""
    name = argv[argv.index("--config") + 1]
    from patternenhancer.Bridge.cli import recipe_path

    return Path(recipe_path(name)).read_text()


def running():
    return bool(JOB) and JOB["proc"].poll() is None


def start(argv, folder):
    """Run `patternenhancer <argv>` in the background, logging to <folder>.gui/gui.log. One job at a time. The record and the log
    (they hold the input paths) go beside the output, not into it: an output may be a file, and a DICOM or weight folder
    is what gets copied elsewhere."""
    if running():
        raise RuntimeError("a job is already running: cancel it first")
    side = folder.with_name(folder.name + ".gui")
    record(side, argv, config_text(argv))
    log = side / "gui.log"
    offset = log.stat().st_size if log.exists() else 0
    with open(log, "ab") as f:
        proc = subprocess.Popen(python_command(argv), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    JOB.update(proc=proc, log=log, offset=offset)
    return command_line(argv)


def tail(limit=20000):
    if not JOB:
        return "no job started"
    with open(JOB["log"], "rb") as f:
        f.seek(JOB["offset"])
        text = f.read().decode(errors="replace")[-limit:]
    code = JOB["proc"].poll()
    return f"[{'running' if code is None else f'finished, exit code {code}'}]\n{text}"


def cancel():
    """Stop the job this GUI started (its whole process group), nothing else."""
    if not running():
        return "no job is running"
    os.killpg(JOB["proc"].pid, signal.SIGTERM)
    return "cancel sent"
