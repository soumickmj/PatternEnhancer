"""First use of a weight (slim image) and the weights of other projects (full image). Nothing here uses the network."""
import errno
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import huggingface_hub
import pytest
import torch
import torchvision
from huggingface_hub import constants
from huggingface_hub.errors import GatedRepoError, LocalEntryNotFoundError

from patternenhancer.Bridge import cli
from patternenhancer.Bridge.Registry import cards, weights
from patternenhancer.Bridge.WarpDrives.DeepInverse._common import WEIGHTS
from patternenhancer.Engineering.losses import perceptual

THIRD_PARTY = json.loads(cards.LOCK_FILE.read_text())["third_party"]


@pytest.mark.parametrize("error, message", [
    (GatedRepoError("no", response=httpx.Response(403, request=httpx.Request("GET", "https://huggingface.co"))), "HF_TOKEN"),
    (OSError(errno.EROFS, "Read-only file system"), "PATTERNENHANCER_CACHE"),
    (LocalEntryNotFoundError("no network"), "cannot be reached"),
    (httpx.ConnectError("no network"), "cannot be reached"),
    (PermissionError(errno.EACCES, "Permission denied"), "PATTERNENHANCER_CACHE")])
def test_a_failed_first_download_says_what_to_do(tmp_path, monkeypatch, capsys, error, message):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setenv("PATTERNENHANCER_CACHE", str(tmp_path))
    monkeypatch.setattr(weights, "snapshot_download", fail)
    with pytest.raises(SystemExit, match=message):
        weights._download("hf://someone/thing@abc", "some/weight")
    assert "first use, downloading from huggingface.co/someone/thing" in capsys.readouterr().err


def test_one_variable_moves_every_download(tmp_path):
    code = ("import patternenhancer, torch; from huggingface_hub import constants; from patternenhancer.Bridge.Registry.cards import weight_roots;"
            "print(constants.HF_HUB_CACHE, constants.HF_XET_CACHE, torch.hub.get_dir(), weight_roots()[-1], sep='\\n')")
    env = {k: v for k, v in os.environ.items() if k not in ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE", "TORCH_HOME")}

    def run(**more):
        return subprocess.run([sys.executable, "-c", code], env=env | more, capture_output=True, text=True, check=True).stdout.split()

    c = str(tmp_path)
    assert run(PATTERNENHANCER_CACHE=c) == [f"{c}/huggingface", f"{c}/xet", f"{c}/torch/hub", f"{c}/weights"]
    assert run(PATTERNENHANCER_CACHE=c, HF_HOME="/h", TORCH_HOME="/t") == ["/h/hub", "/h/xet", "/t/hub", f"{c}/weights"]


def test_the_lock_file_names_every_pretrained_weight_the_code_can_load():
    paths = {item["path"] for item in THIRD_PARTY}
    wanted = {f"third-party/hub/models--{repo.replace('/', '--')}/snapshots/{revision}/{name}"
              for repo, name, revision in WEIGHTS.values()}
    for ctor, *_ in perceptual._TORCHVISION.values():
        wanted.add("third-party/torch/hub/checkpoints/" + Path(torchvision.models.get_model_weights(ctor).DEFAULT.url).name)
    assert paths == wanted
    assert all(len(item["sha256"]) == 64 and item["licence"] for item in THIRD_PARTY)


def test_fetch_and_the_build_check_cover_the_weights_of_other_projects(tmp_path, monkeypatch):
    source = tmp_path / "source.pth"
    source.write_bytes(b"weights")
    item = {"path": "third-party/hub/x/w.pth", "source": "hf://a/b@c0/w.pth", "sha256": cards.sha256(source)}
    web = item | {"path": "third-party/torch/y.pth", "source": "https://example.org/y.pth"}
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"third_party": [item, web], "weights": []}))
    monkeypatch.setattr(cards, "LOCK_FILE", lock)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *args, **kwargs: source)
    monkeypatch.setattr(torch.hub, "download_url_to_file", lambda url, target, progress: Path(target).write_bytes(b"weights"))
    out = tmp_path / "out"
    cli.main(["weights", "fetch", str(out)])
    check = [sys.executable, str(Path(__file__).parents[1] / "containers" / "check_weights.py"), str(lock), str(out)]
    assert subprocess.run(check).returncode == 0
    (out / web["path"]).write_bytes(b"other")
    assert subprocess.run(check, capture_output=True).returncode == 1
    source.write_bytes(b"changed on the Hub")
    with pytest.raises(SystemExit, match="not the file in the lock file"):
        cli.main(["weights", "fetch", str(out)])
    assert not (out / item["path"]).exists()


def test_perceptual_weights_already_on_disk_work_offline(tmp_path, monkeypatch):
    name, (ctor, *_) = next(iter(perceptual._TORCHVISION.items()))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    file = tmp_path / "hub" / "checkpoints" / Path(torchvision.models.get_model_weights(ctor).DEFAULT.url).name
    file.parent.mkdir(parents=True)
    torch.save(ctor(weights=None).state_dict(), file)
    assert len(perceptual._torchvision(name, None, True)) > 1
