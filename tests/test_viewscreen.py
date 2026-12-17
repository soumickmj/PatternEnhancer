"""GUI: callbacks as plain functions, path safety, command lines, the server, and the public Space demo."""
import importlib.util
import json
import shlex
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from patternenhancer.Bridge.cli import main
from patternenhancer.Viewscreen import actions as A
from patternenhancer.Viewscreen import gui, panels

ROOT = Path(__file__).parents[1]
FORM = {"action": "infer", "inputs": "", "weight": "", "config": "", "output": "", "method": "full", "rank": None, "device": "",
        "extra": "", "backend": "slurm", "gpus": 1, "cpus": 4, "time": "01:00:00", "mem": "8G", "partition": "", "name": "j",
        "container": "", **{a: None for a in A.AXIS_NAMES}, "params": ""}


@pytest.fixture
def root(tmp_path):
    (tmp_path / "my data").mkdir()
    return tmp_path.resolve()


def wait(seconds=60):
    end = time.time() + seconds
    while A.running() and time.time() < end:
        time.sleep(0.2)


def test_path_outside_roots_is_refused(root, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (root / "link").symlink_to(outside)
    for bad in ("../x", f"{root}/../x", str(outside), "/etc/passwd", "link/secret.nii", "~"):
        with pytest.raises(PermissionError):
            A.safe_path([root], bad, exist=False)
    assert A.safe_path([root], "my data", exist=True) == root / "my data"
    with pytest.raises(FileNotFoundError):
        A.safe_path([root], "missing")


def test_paths_with_spaces_and_quotes_stay_one_argument(root):
    odd = root / "my data" / "it's \"x\" $HOME;rm.npy"
    odd.write_bytes(b"")
    argv, out = A.build_run([root], {**FORM, "inputs": str(odd), "output": "out dir", "weight": str(root / "my data")})
    assert argv[argv.index("--input") + 1] == str(odd) and argv[argv.index("--output") + 1] == str(root / "out dir")
    assert shlex.split(A.command_line(argv)) == ["patternenhancer", *argv]  # copy-paste into a shell gives the same arguments
    assert A.python_command(argv)[:3] == [sys.executable, "-m", "patternenhancer.Bridge.cli"]


def test_run_form_refuses_outside_paths_and_loose_options(root):
    with pytest.raises(PermissionError):
        A.build_run([root], {**FORM, "inputs": "/etc/passwd", "output": "o", "weight": "x"})
    with pytest.raises(PermissionError):
        A.build_run([root], {**FORM, "action": "train", "config": "reconresnet-2d-varden1d30", "output": "../o"})
    with pytest.raises(ValueError, match="key=value"):
        A.build_run([root], {**FORM, "action": "train", "config": "reconresnet-2d-varden1d30", "output": "o", "extra": "; rm -rf /"})
    argv, _ = A.build_run([root], {**FORM, "action": "train", "config": "reconresnet-2d-varden1d30", "output": "o",
                                   "extra": "--trainer.max_epochs=1"})
    assert argv[:3] == ["train", "--config", "reconresnet-2d-varden1d30"] and argv[3] == "--output" and argv[-1] == "--trainer.max_epochs=1"


def test_launcher_wraps_the_same_command(root):
    argv, out = A.build_run([root], {**FORM, "action": "train", "config": "reconresnet-2d-varden1d30", "output": "o"})
    full = A.wrap_launch([root], {**FORM, "partition": "gpu a"}, argv, out, dry=True)
    assert full[0] == "launch" and "--dry-run" in full and full[full.index("--") + 1:] == argv
    assert full[full.index("--partition") + 1] == "gpu a" and full[full.index("--logs") + 1] == str(root / "o.gui" / "jobs")


def test_find_matches_the_cli(capsys):
    values = [None] * len(A.AXIS_NAMES) + ["fraction=0.3"]
    values[A.AXIS_NAMES.index("modality")] = "mri"
    ready, near, recipes, possible, command, pick = panels.find(*values)
    assert command == "patternenhancer list --modality mri --param fraction=0.3"
    main(["list", "--modality", "mri", "--param", "fraction=0.3"])
    text = capsys.readouterr().out
    assert all(r[0] in text for r in ready + near + recipes + possible) and recipes
    assert panels.card_details(recipes[0][0])["arch"] == recipes[0][2]


def test_job_runs_logs_records_and_cancels(root, monkeypatch):
    out = root / "out dir"
    shown = A.start(["list", "--modality", "ct"], out)
    wait()
    assert shown == "patternenhancer list --modality ct" and "exit code 0" in A.tail() and "Ready weights" in A.tail()
    record = (root / "out dir.gui" / "gui_command.txt").read_text()
    assert "patternenhancer list --modality ct" in record and "patternenhancer 0." in record
    monkeypatch.setattr(A, "python_command", lambda argv: [sys.executable, "-c", "import time; time.sleep(60)"])
    A.start(["list"], out)
    with pytest.raises(RuntimeError, match="already running"):
        A.start(["list"], out)
    A.cancel()
    wait(10)
    assert not A.running() and "exit code -15" in A.tail()


def test_configure_never_overwrites_silently(root):
    text = panels.load_recipe([root], "reconresnet-2d-varden1d30")[0]
    edited = panels.apply_form(text, 3, 0.5, 2)
    assert "max_epochs: 3" in edited and "lr: 0.5" in edited and "batch_size: 2" in edited and "arch: reconresnet" in edited
    target = root / "my data" / "mine.yaml"
    assert "saved" in panels.save_config([root], str(target), edited, False)
    with pytest.raises(FileExistsError):
        panels.save_config([root], str(target), text, False)
    assert "max_epochs: 3" in target.read_text()
    panels.save_config([root], str(target), text, True)
    assert "max_epochs: 50" in target.read_text()
    assert "mine.yaml" in (target.parent / "gui_command.txt").read_text()
    for bad in ("../mine.yaml", "/tmp/mine.yaml"):
        with pytest.raises(PermissionError):
            panels.save_config([root], bad, text, True)
    with pytest.raises(ValueError):
        panels.save_config([root], "mine.txt", text, True)


@pytest.mark.slow
def test_configure_validates_through_print_config(root):
    text = panels.load_recipe([root], "reconresnet-2d-varden1d30")[0]
    assert panels.validate(text) == "valid"
    assert panels.validate(text.replace("max_epochs: 50", "max_epochs: many")).startswith("invalid")


def test_view_slice_and_metrics(root):
    rng = np.random.default_rng(0)
    ref = rng.random((6, 24, 24)).astype("float32")
    np.save(root / "ref.npy", ref)
    np.save(root / "out.npy", ref + 0.1)
    np.save(root / "in.npy", ref + 0.5)
    info = panels.volume_info([root], 0, "in.npy", "out.npy", "ref.npy")
    assert info[0]["maximum"] == 5
    fig, metrics = panels.view([root], "in.npy", "out.npy", "ref.npy", 0, 2, 0, 0)
    assert len(fig.axes) == 5 and metrics["output"]["rmse"] == pytest.approx(0.1, rel=1e-4)
    assert metrics["input"]["rmse"] == pytest.approx(0.5, rel=1e-4) and metrics["output"]["psnr"] > metrics["input"]["psnr"]
    with pytest.raises(PermissionError):
        panels.view([root], "../in.npy", "", "", 0, 0, 0, 0)


def test_simulate_preview_on_phantom(root):
    fig, note = panels.preview([root], "reconresnet-2d-varden1d30", "", True, 1, 7)
    assert len(fig.axes) == 4 and "slice 1" in note
    again, _ = panels.preview([root], "reconresnet-2d-varden1d30", "", True, 1, 7)
    assert np.array_equal(fig.axes[2].images[0].get_array(), again.axes[2].images[0].get_array())  # same seed, same slice
    with pytest.raises(PermissionError):
        panels.preview([root], "reconresnet-2d-varden1d30", "../a.npy", False, 0, 7)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_server_serves_page_and_api(root):
    gr = pytest.importorskip("gradio")
    app = gui.build_app([root])
    port = free_port()
    app.launch(server_name="127.0.0.1", server_port=port, share=False, prevent_thread_lock=True, quiet=True,
               allowed_paths=[str(root)])
    try:
        base = f"http://127.0.0.1:{port}"
        assert urllib.request.urlopen(base + "/").status == 200
        config = json.loads(urllib.request.urlopen(base + "/config").read())
        assert "Not a medical device" in json.dumps(config) and config["analytics_enabled"] is False
        assert gr.__version__.split(".")[0] == "6"
        client = pytest.importorskip("gradio_client").Client(base, verbose=False)
        ready, near, recipes, possible, command, _ = client.predict(*[None] * len(A.AXIS_NAMES), "", api_name="/find")
        assert command == "patternenhancer list" and recipes["data"]
        with pytest.raises(urllib.error.HTTPError):  # files outside the roots are not served
            urllib.request.urlopen(f"{base}/gradio_api/file=/etc/passwd")
    finally:
        app.close()


def test_gui_command_is_registered_and_local_by_default():
    import argparse

    from patternenhancer.Bridge.cli import COMMANDS

    parser = argparse.ArgumentParser()
    COMMANDS["gui"][1].arguments(parser)
    args = parser.parse_args([])
    assert (args.host, args.port) == ("127.0.0.1", 7860)


def test_space_demo_runs_and_has_no_upload():
    folder = ROOT / "Viewscreen" / "space"
    spec = importlib.util.spec_from_file_location("space_app", folder / "app.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    truth, mask = demo.phantom(1), demo.mask1d(0.3, 0.08, 1)
    y = mask * demo.fft2(truth)
    zero_filled = np.abs(demo.ifft2(y)).clip(0, 1)
    assert abs(mask.mean() - 0.3) < 0.02
    assert demo.psnr(demo.tv_reconstruct(y, mask), truth) > demo.psnr(zero_filled, truth) + 3
    assert len(demo.run(0.3, 0.05, 1).axes) == 4
    assert not [c for c in demo.demo.blocks.values() if type(c).__name__ in ("File", "UploadButton", "Image", "Dicom")]
    readme = (folder / "README.md").read_text()
    assert readme.startswith("---\n") and "sdk: gradio" in readme and "app_file: app.py" in readme
    assert "Not a medical device" in (folder / "app.py").read_text()
