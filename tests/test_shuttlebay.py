"""Job launchers: script content per backend, valid bash, safe quoting, and a real local run."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from patternenhancer.Bridge.cli import main
from patternenhancer.Shuttlebay import launch  # noqa: F401  (registers the command)

TRICKY = ["infer", "--input", "/data/my case/it's \"x\"_{task}.nii.gz", "--output", "$HOME/out;rm -rf x"]


def script(capsys, *argv):
    main(["launch", "--dry-run", *argv])
    return capsys.readouterr().out


def bash_ok(text, tmp_path):
    path = tmp_path / "job.sh"
    path.write_text(text)
    subprocess.run(["bash", "-n", str(path)], check=True)


@pytest.mark.parametrize("backend", ["slurm", "pbs", "lsf", "local"])
def test_every_backend_is_valid_bash_and_quotes(capsys, tmp_path, backend):
    text = script(capsys, "--backend", backend, "--gpus", "2", "--array", "4", "--partition", "gpuq", "--mem", "8G",
                  "--time", "01:30:00", "--container", "/img dir/m.sif", "--bind", "/a b:/a b", "--", *TRICKY)
    bash_ok(text, tmp_path)
    assert "'/img dir/m.sif'" in text and "--nv" in text and "--bind '/a b:/a b'" in text
    assert "command -v apptainer || command -v singularity" in text
    assert "'$HOME/out;rm -rf x'" in text  # never expanded by the job shell
    assert "_{task}" not in text  # replaced by the scheduler's index variable


def test_slurm_directives_and_multi_gpu(capsys):
    text = script(capsys, "--backend", "slurm", "--gpus", "4", "--nodes", "2", "--cpus", "8", "--mem", "32G",
                  "--time", "2-00:00:00", "--partition", "gpuq", "--name", "run1", "--array", "3", "--", "list")
    for line in ("--job-name=run1", "--nodes=2", "--ntasks-per-node=4", "--cpus-per-task=8", "--mem=32768M",
                 "--time=48:00:00", "--partition=gpuq", "--gres=gpu:4", "--array=0-2"):
        assert f"#SBATCH {line}" in text
    assert "\nexport SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK\nsrun patternenhancer list\n" in text


def test_slurm_single_gpu_has_no_srun_and_gres_overrides(capsys):
    text = script(capsys, "--backend", "slurm", "--gpus", "1", "--gres", "gpu:a100:1", "--", "list")
    assert "srun" not in text and "#SBATCH --gres=gpu:a100:1" in text and "gpu:1" not in text


def test_a_raw_gpu_request_reaches_the_container(capsys):
    out = script(capsys, "--backend", "slurm", "--gres", "gpu:a100:1", "--container", "m.sif", "--", "list")
    assert " exec --nv m.sif " in out


def test_pbs_and_lsf_directives(capsys):
    pbs = script(capsys, "--backend", "pbs", "--gpus", "1", "--mem", "2048M", "--time", "00:10:00", "--array", "2",
                 "--partition", "q1", "--", "list")
    assert "#PBS -l select=1:ncpus=4:mem=2048mb:ngpus=1" in pbs and "#PBS -J 0-1" in pbs and "#PBS -q q1" in pbs
    assert "walltime=0:10:00" in pbs and 'cd "$PBS_O_WORKDIR"' in pbs
    lsf = script(capsys, "--backend", "lsf", "--gpus", "2", "--time", "01:30:30", "--array", "5", "--", "list")
    assert "#BSUB -J patternenhancer[1-5]" in lsf and '#BSUB -gpu "num=2"' in lsf and "#BSUB -W 1:31" in lsf


def test_config_shortcut_and_errors(capsys):
    assert "patternenhancer train --config 'a b.yaml' --output 'a b'" in script(capsys, "--backend", "local", "--config", "a b.yaml")
    for bad in (["--backend", "local"], ["--backend", "local", "--config", "x.yaml", "--", "list"],
                ["--backend", "slurm", "--", "list", "{task}"], ["--mem", "lots", "--", "list"],
                ["--time", "soon", "--", "list"], ["--name", "a;b", "--", "list"], ["--gres", "gpu:1;x", "--", "list"],
                ["--backend", "pbs", "--nodes", "2", "--", "list"]):
        with pytest.raises(SystemExit):
            main(["launch", "--dry-run", *bad])


def test_auto_picks_first_scheduler_on_path(tmp_path, monkeypatch):
    for exe in ("qsub", "bsub"):
        (tmp_path / exe).write_text("#!/bin/sh\n")
        (tmp_path / exe).chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert launch.pick_backend("auto") == "pbs"
    (tmp_path / "qsub").unlink()
    assert launch.pick_backend("auto") == "lsf"
    (tmp_path / "bsub").unlink()
    assert launch.pick_backend("auto") == "local"


def test_local_run_passes_arguments_exactly_and_expands_array(tmp_path, monkeypatch):
    fake = tmp_path / "bin" / "patternenhancer"
    fake.parent.mkdir()
    fake.write_text('#!/bin/sh\nprintf "[%s]\\n" "$@" >> "$OUT"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}:{os.environ['PATH']}")
    monkeypatch.setenv("OUT", str(tmp_path / "args.txt"))
    with pytest.raises(SystemExit) as done:
        main(["launch", "--backend", "local", "--logs", str(tmp_path / "logs"), "--array", "2", "--", *TRICKY])
    assert done.value.code == 0
    got = (tmp_path / "args.txt").read_text().splitlines()
    one = [f"[{a}]" for a in TRICKY]
    assert got == [x.replace("{task}", "0") for x in one] + [x.replace("{task}", "1") for x in one]
    assert len(list((tmp_path / "logs").glob("patternenhancer-*.sh"))) == 1  # the resolved script is kept


@pytest.mark.slow
def test_local_run_patternenhancer_list(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}:{os.environ['PATH']}")
    code = ("import sys, patternenhancer.Shuttlebay.launch; from patternenhancer.Bridge.cli import main; "
            "main(['launch', '--backend', 'local', '--logs', sys.argv[1], '--', 'list'])")
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "Ready weights" in out.stdout
