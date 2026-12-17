"""`patternenhancer launch`: render one small script for SLURM, PBS, LSF or plain bash, save it, submit it.

The templates are in `templates/`. The job runs `patternenhancer <command>`, optionally inside `apptainer exec`.
Memory units: SLURM and PBS get megabytes explicitly; LSF `rusage[mem=]` and its limit use the site default unit (often MB).
"""
import argparse
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path

from ..Bridge.cli import command

BACKENDS = ("slurm", "pbs", "lsf", "local")
SUBMIT = {"slurm": "sbatch", "pbs": "qsub", "lsf": "bsub"}
# how a job script reads its own array index (0-based everywhere; LSF counts from 1)
TASK = {"slurm": "${SLURM_ARRAY_TASK_ID}", "pbs": "${PBS_ARRAY_INDEX}", "lsf": "$((LSB_JOBINDEX - 1))", "local": "${task}"}
JOB_ID = {"slurm": "%j", "pbs": "", "lsf": "%J"}
ARRAY_JOB_ID = {"slurm": "%A_%a", "pbs": "", "lsf": "%J_%I"}


def pick_backend(name):
    if name != "auto":
        return name
    return next((b for b, exe in SUBMIT.items() if shutil.which(exe)), "local")


def megabytes(text):
    m = re.fullmatch(r"(\d+)\s*([KMGT]?)B?", text.strip().upper())
    if not m:
        raise SystemExit(f"--mem {text!r}: use a number with K, M, G or T, for example 8G")
    return max(1, int(m[1]) * {"K": 1, "M": 1024, "G": 1024**2, "T": 1024**3, "": 1024}[m[2]] // 1024)


def seconds(text):
    m = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d\d):(\d\d)", text.strip())
    if not m:
        raise SystemExit(f"--time {text!r}: use HH:MM:SS or D-HH:MM:SS")
    d, h, mi, s = (int(v or 0) for v in m.groups())
    return ((d * 24 + h) * 60 + mi) * 60 + s


def word(arg, task_expr):
    """One shell word; the placeholder {task} becomes the scheduler's array index, everything else is quoted."""
    return f'"{task_expr}"'.join(shlex.quote(p) if p else "" for p in arg.split("{task}")) or "''"


def render(args, backend, command_line):
    """The job script as text."""
    if not args.array and any("{task}" in a for a in command_line):
        raise SystemExit("the command uses {task}: add --array N")
    if re.search(r"[\x00-\x1f\x7f]", str(args.logs)):
        raise SystemExit("--logs: control characters (a new line would end the scheduler directive) are not allowed")
    for label, value in (("--name", args.name), ("--partition", args.partition or "x")):
        if not re.fullmatch(r"[\w.:@+-]+", value):
            raise SystemExit(f"{label} {value!r}: only letters, digits and . : @ + - _ are allowed")
    if args.nodes > 1 and backend != "slurm":
        raise SystemExit("--nodes > 1 is only supported on SLURM (Lightning reads the SLURM environment)")
    if args.gres and not re.fullmatch(r"[\w.,=-]+" if backend == "pbs" else r"[\w.:,=-]+", args.gres):
        raise SystemExit(f"--gres {args.gres!r}: only letters, digits and . , = - _ {'' if backend == 'pbs' else 'and : '}are allowed")
    task = TASK[backend]
    multi = args.gpus > 1 or args.nodes > 1
    words = " ".join(word(a, task) for a in command_line)
    run, lines = f"patternenhancer {words}", []
    if args.container:
        lines.append('RT=$(command -v apptainer || command -v singularity) || '
                     '{ echo "neither apptainer nor singularity found" >&2; exit 1; }')
        flags = (["--nv"] if args.gpus or args.gres else []) + (["--bind", shlex.quote(",".join(args.bind))] if args.bind else [])
        run = " ".join(['"$RT" exec', *flags, shlex.quote(args.container), run])
    if backend == "slurm" and multi:
        # Lightning reads the SLURM environment: one task per GPU; srun (22.05+) does not inherit --cpus-per-task
        lines.append("export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK")
        run = f"srun {run}"
    secs = seconds(args.time)
    jobid = (ARRAY_JOB_ID if args.array else JOB_ID).get(backend, "")
    fields = dict(name=args.name, nodes=args.nodes, tasks=max(args.gpus, 1), cpus=args.cpus, mem_mb=megabytes(args.mem),
                  time=f"{secs // 3600}:{secs % 3600 // 60:02d}:{secs % 60:02d}", logs=shlex.quote(str(args.logs)),
                  jobid=jobid, jobname=args.name, slots=args.cpus * args.nodes, select_extra="")
    extra = []
    if backend == "slurm":
        gres = args.gres or (f"gpu:{args.gpus}" if args.gpus else "")
        if args.partition:
            extra.append(f"#SBATCH --partition={args.partition}")
        if gres:
            extra.append(f"#SBATCH --gres={gres}")
        if args.array:
            extra.append(f"#SBATCH --array=0-{args.array - 1}")
    elif backend == "pbs":
        fields["select_extra"] = ":" + args.gres if args.gres else f":ngpus={args.gpus}" if args.gpus else ""
        if args.partition:
            extra.append(f"#PBS -q {args.partition}")
        if args.array:
            extra.append(f"#PBS -J 0-{args.array - 1}")
    elif backend == "lsf":
        minutes = -(-secs // 60)
        fields["time"] = f"{minutes // 60}:{minutes % 60:02d}"
        fields["jobname"] = f"{args.name}[1-{args.array}]" if args.array else args.name
        gpu = args.gres or (f"num={args.gpus}" if args.gpus else "")
        if args.partition:
            extra.append(f"#BSUB -q {args.partition}")
        if gpu:
            extra.append(f'#BSUB -gpu "{gpu}"')
    if backend == "local" and args.array:
        run = f"for task in $(seq 0 {args.array - 1}); do\n  {run}\ndone"
    fields.update(extra="\n".join(extra), body="\n".join([*lines, run]))
    template = (Path(__file__).parent / "templates" / f"{backend}.sh").read_text()
    return template.format(**fields)


@command("launch", "submit any patternenhancer command to SLURM, PBS, LSF or run it with bash")
def launch(args):
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if args.config:
        if cmd:
            raise SystemExit("give either --config or a command after --, not both")
        cmd = ["train", "--config", args.config, "--output", Path(args.config).stem]
    if not cmd:
        raise SystemExit("nothing to run: give --config my.yaml, or a command after --")
    backend = pick_backend(args.backend)
    args.logs = args.logs.resolve()
    script = render(args, backend, cmd)
    if args.dry_run:
        print(script, end="")
        return
    args.logs.mkdir(parents=True, exist_ok=True)
    path = args.logs / f"{args.name}-{time.strftime('%Y%m%d-%H%M%S')}.sh"
    path.write_text(script)
    print(f"script: {path}")
    if backend == "local":
        raise SystemExit(subprocess.run(["bash", str(path)]).returncode)
    # bsub reads the #BSUB lines from stdin only
    run = (subprocess.run(["bsub"], stdin=path.open(), check=False) if backend == "lsf"
           else subprocess.run([SUBMIT[backend], str(path)], check=False))
    raise SystemExit(run.returncode)


def _arguments(p):
    p.add_argument("--backend", choices=("auto", *BACKENDS), default="auto",
                   help="auto: sbatch, qsub, bsub on PATH in that order, otherwise bash")
    p.add_argument("--config", help="shortcut for: -- train --config CONFIG --output <name of CONFIG>")
    p.add_argument("--gpus", type=int, default=0, help="per node")
    p.add_argument("--nodes", type=int, default=1, help="number of nodes")
    p.add_argument("--cpus", type=int, default=4, help="per node")
    p.add_argument("--mem", default="16G", help="per node")
    p.add_argument("--time", default="24:00:00", help="HH:MM:SS or D-HH:MM:SS")
    p.add_argument("--partition", help="SLURM partition, PBS or LSF queue")
    p.add_argument("--name", default="patternenhancer", help="job name")
    p.add_argument("--gres", help="raw GPU request replacing --gpus in the directive, for example gpu:a100:2")
    p.add_argument("--array", type=int, metavar="N", help="array job of N tasks; {task} in the command is the index 0..N-1")
    p.add_argument("--container", metavar="IMAGE.sif", help="run inside apptainer exec (singularity when absent)")
    p.add_argument("--bind", action="append", default=[], metavar="SRC[:DST]", help="host folder to show inside the container (repeatable)")
    p.add_argument("--logs", type=Path, default=Path("patternenhancer-jobs"), help="folder for the saved script and scheduler logs")
    p.add_argument("--dry-run", action="store_true", help="print the script, submit nothing")
    p.add_argument("cmd", nargs=argparse.REMAINDER, help="-- <patternenhancer command and arguments>")


launch.arguments = _arguments
