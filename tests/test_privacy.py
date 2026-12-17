"""Security review fixes: identifiers in DICOM output and audits, hash checks of weights, launcher and GUI hardening."""
import hashlib
import json
import re
import socket
import stat
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import pytest
import torch
from test_io import make_series
from test_pcct import write_series
from test_viewscreen import FORM

from patternenhancer.Bridge import cli
from patternenhancer.Bridge.Registry import Setting, WeightCard, resolve, save_weight, weights
from patternenhancer.Bridge.Registry.cards import sha256
from patternenhancer.Engineering.datasets import cohort, io
from patternenhancer.Viewscreen import actions as A

ROOT = Path(__file__).parents[1]
PRIVATE = ("Doe", "MRN-4711", "John", "555-1234", "OTHER99", "Hospital", "PPS", "Chest")


def tag_series(folder, **tags):
    """Identifiers in free-text and sequence tags, which the basic profile subset has to empty."""
    for file in folder.glob("*.dcm"):
        ds = pydicom.dcmread(file)
        ds.ProtocolName, ds.ImageComments = "Doe protocol", "patient John, call 555-1234"
        ds.PerformedProcedureStepDescription, ds.PerformedProcedureStepID = "PPS John", "PPS1"
        ds.RequestedProcedureDescription = "Doe, John"
        ds.OtherPatientIDsSequence = [pydicom.Dataset()]
        ds.OtherPatientIDsSequence[0].PatientID = "OTHER99"
        ds.ReferencedStudySequence = [pydicom.Dataset()]
        ds.ReferencedStudySequence[0].ReferencedSOPClassUID = "1.2.840.10008.3.1.2.3.1"
        ds.ReferencedStudySequence[0].ReferencedSOPInstanceUID = "1.2.3.4.5"
        for key, value in tags.items():
            setattr(ds, key, value)
        ds.save_as(file)


def text_of(folder):
    return b"".join(f.read_bytes() for f in sorted(folder.glob("*.dcm"))).decode("latin-1")


def test_deidentify_empties_free_text_and_only_claims_what_is_true(tmp_path):
    make_series(tmp_path / "in")
    tag_series(tmp_path / "in", BurnedInAnnotation="NO")
    volume = io.read(tmp_path / "in")
    out = io.write(volume, tmp_path / "out", deidentify=True)
    assert not [p for p in PRIVATE if p in text_of(out)]
    ds = pydicom.dcmread(next(out.glob("*.dcm")))
    assert ds.PatientIdentityRemoved == "YES" and "ReferencedSeriesSequence" in ds and not ds.ReferencedSeriesSequence
    plain = text_of(io.write(volume, tmp_path / "plain"))
    assert "Doe protocol" in plain and "OTHER99" in plain  # only removed on request
    for value in ("YES", None):  # burnt-in text, or unknown: the pixels may show a name
        folder = tmp_path / f"in-{value}"
        make_series(folder)
        tag_series(folder, **({"BurnedInAnnotation": value} if value else {}))
        with pytest.warns(UserWarning, match="BurnedInAnnotation"):
            written = io.write(io.read(folder), tmp_path / f"out-{value}", deidentify=True)
        assert pydicom.dcmread(next(written.glob("*.dcm"))).PatientIdentityRemoved == "NO"


def test_derived_series_names_its_source_and_has_a_new_content_time(tmp_path):
    make_series(tmp_path / "in")
    source = pydicom.dcmread(next((tmp_path / "in").glob("*.dcm")))
    ds = pydicom.dcmread(next(io.write(io.read(tmp_path / "in"), tmp_path / "out").glob("*.dcm")))
    assert ds.ReferencedSeriesSequence[0].SeriesInstanceUID == source.SeriesInstanceUID
    assert ds.SeriesInstanceUID != source.SeriesInstanceUID and ds.ContentDate == date.today().strftime("%Y%m%d")


def test_pseudonyms_do_not_merge_patients_and_the_series_uid_is_not_kept(tmp_path, monkeypatch):
    for name in ("a", "b"):
        make_series(tmp_path / name)
        tag_series(tmp_path / name, PatientID="")  # no ID in the headers; another study each
    a, b = io.read(tmp_path / "a"), io.read(tmp_path / "b")
    assert a.meta["subject"] != b.meta["subject"] and a.meta["subject"] != "sub-e3b0c44298fc"
    uid = pydicom.dcmread(next((tmp_path / "a").glob("*.dcm"))).SeriesInstanceUID
    assert uid not in json.dumps(a.meta, default=str) and a.meta["series_uid"].startswith("ser-")
    plain = cohort_pseudonym("MRN-4711")
    monkeypatch.setenv("PATTERNENHANCER_PSEUDONYM_KEY", "secret")
    keyed = cohort_pseudonym("MRN-4711")
    assert keyed != plain and plain == "sub-" + hashlib.sha256(b"MRN-4711").hexdigest()[:12]  # the key changes it


def cohort_pseudonym(patient_id):
    from patternenhancer.Engineering.datasets.io.dicom import _pseudonym

    return _pseudonym(patient_id)


def test_audit_reports_series_without_patient_id_and_protects_the_key_file(tmp_path):
    root = tmp_path / "pacs"
    write_series(root / "x", np.zeros((6, 8, 8)), 1.0, PatientID="", ManufacturerModelName="=HYPERLINK(1)")
    cli.main(["cohort", "audit", "--root", str(root), "--output", str(tmp_path / "out"), "--links"])
    table = pd.read_csv(tmp_path / "out" / "audit.csv", keep_default_na=False, dtype=str)
    assert table.patient.tolist() == [""] and table.problem[0].startswith("no PatientID")
    assert table.scanner[0] == "'=HYPERLINK(1)" and (tmp_path / "out" / "series" / table.series[0]).is_dir()
    assert stat.S_IMODE((tmp_path / "out" / "folders-CONFIDENTIAL.csv").stat().st_mode) == 0o600
    assert stat.S_IMODE((tmp_path / "out").stat().st_mode) == 0o700
    table["scanner"], table["contrast"], table["anatomy"], table["stent"] = "A", "no", "x", "no"
    with pytest.raises(ValueError, match="series without a patient"):
        cohort.split_cohort(table.replace("", pd.NA))
    assert cohort.split_cohort(table.assign(patient="p1"))["patient"].tolist() == ["p1"]


def weight_folder(tmp_path, value=1.0):
    card = WeightCard(id="a/b", arch="a", setting=Setting())
    return save_weight(tmp_path / "w", {"x": torch.full((2,), value)}, {"arch": "a"}, card)


def lock_for(folder, tmp_path, monkeypatch, **changes):
    entry = {"repo": "r/r", "revision": "v1", "sha256": sha256(folder / "model.safetensors"),
             "config_sha256": sha256(folder / "config.json"), "card": {"id": "a/b", "arch": "a", "setting": {}}, **changes}
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"weights": [entry]}))
    for module in (weights, sys.modules["patternenhancer.Bridge.Registry.cards"]):
        monkeypatch.setattr(module, "LOCK_FILE", lock)
    return lock


def test_a_weight_without_any_hash_is_refused(tmp_path, monkeypatch):
    card = weight_folder(tmp_path)
    assert resolve(card.path).sha256 == card.sha256 and card.sha256
    card.sha256 = ""
    card.write(card.path)
    with pytest.raises(ValueError, match="neither the card nor the lock file"):
        resolve(card.path)


def test_the_lock_file_hash_wins_over_the_folder_and_covers_config_json(tmp_path, monkeypatch):
    folder = Path(weight_folder(tmp_path).path)
    lock_for(folder, tmp_path, monkeypatch)
    assert resolve(folder).id == "a/b"
    (folder / "config.json").write_text(json.dumps({"arch": "a", "physics": {"type": "other"}}))
    with pytest.raises(ValueError, match="config.json has hash"):
        resolve(folder)
    # a swapped weight whose card (self-attested) was updated to match is still not the locked one
    other = weight_folder(tmp_path / "x", 2.0)
    lock_for(folder, tmp_path, monkeypatch, config_sha256="")
    with pytest.raises(ValueError, match="expected"):
        resolve(other.path)


def test_lock_command_records_config_hash_and_check_weights_enforces_it(tmp_path, monkeypatch):
    root = tmp_path / "root"
    card = WeightCard(id="a/b", arch="a", setting=Setting())
    save_weight(root / "a" / "b", {"x": torch.ones(2)}, {"arch": "a"}, card)
    lock = tmp_path / "lock.json"
    for module in (weights, sys.modules["patternenhancer.Bridge.Registry.cards"]):
        monkeypatch.setattr(module, "LOCK_FILE", lock)
    cli.main(["weights", "lock", "--root", str(root), "--org", "me"])
    entry = json.loads(lock.read_text())["weights"][0]
    assert entry["config_sha256"] == sha256(root / "a" / "b" / "config.json")

    def check():
        return subprocess.run([sys.executable, str(ROOT / "containers" / "check_weights.py"), str(lock), str(root)],
                              capture_output=True, text=True)

    assert check().returncode == 0
    (root / "a" / "b" / "config.json").write_text("{}")
    assert "config.json" in check().stderr
    cli.main(["weights", "lock", "--root", str(root), "--org", "me", "--revision", "v2"])
    assert json.loads(lock.read_text())["weights"][0]["revision"] == "v2"  # v1 on the Hub has the old config.json


def test_launcher_refuses_control_characters_and_pbs_has_no_blanket_environment(capsys, tmp_path):
    for argv in (["--logs", str(tmp_path / "x\ntouch PWN\n#")], ["--backend", "pbs", "--gres", "x:mem=1tb"]):
        with pytest.raises(SystemExit):
            cli.main(["launch", "--dry-run", *argv, "--", "list"])
    cli.main(["launch", "--dry-run", "--backend", "pbs", "--", "list"])
    out = capsys.readouterr().out
    assert "#PBS -V" not in out and "#PBS -v PATH" in out


def test_gui_paths_refuse_control_characters_and_records_stay_beside_the_output(tmp_path):
    root = tmp_path.resolve()
    with pytest.raises(ValueError, match="control"):
        A.safe_path([root], "out\nx", exist=False)
    out = root / "o.nii.gz"  # an output file name: must not become a directory
    A.start(["list", "--modality", "ct"], out)
    while A.running():
        pass
    assert not out.exists() and "patternenhancer list" in (root / "o.nii.gz.gui" / "gui_command.txt").read_text()


def test_gui_asks_for_a_login(tmp_path, monkeypatch, capsys):
    gr = pytest.importorskip("gradio")
    from patternenhancer.Viewscreen import gui as page

    app = page.build_app([tmp_path])
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    seen = {}
    real = gr.Blocks.launch

    def launch(self, **kwargs):
        seen.update(kwargs)
        return real(self, **{**kwargs, "prevent_thread_lock": True, "quiet": True, "server_port": port})

    monkeypatch.setattr(page, "build_app", lambda roots: app)
    monkeypatch.setattr(gr.Blocks, "launch", launch)
    cli.main(["gui", "--root", str(tmp_path), "--port", str(port)])
    try:
        user, password = seen["auth"]
        assert password in capsys.readouterr().out and len(password) >= 16
        base = f"http://127.0.0.1:{port}"
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(f"{base}/gradio_api/file={tmp_path}/x")
        assert error.value.code in (401, 403)
        client = pytest.importorskip("gradio_client").Client(base, auth=(user, password), verbose=False)
        assert client.predict(*[None] * len(A.AXIS_NAMES), "", api_name="/find")[4] == "patternenhancer list"
    finally:
        app.close()


def test_extra_options_are_not_confined_to_the_roots(tmp_path):
    """Documented: the roots limit the GUI's own file access, not what LightningCLI is told to read or write."""
    form = {**FORM, "action": "train", "config": "reconresnet-2d-varden1d30", "output": "o",
            "extra": "--trainer.default_root_dir=/elsewhere"}
    argv, _ = A.build_run([tmp_path.resolve()], form)
    assert "--trainer.default_root_dir=/elsewhere" in argv
    assert "rights" in (ROOT / "docs" / "patient-data.md").read_text()


def test_ci_and_image_are_pinned_and_not_root():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert all(re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", u) for u in re.findall(r"uses: (\S+)", ci))
    assert "unsafe-best-match" not in ci
    assert re.search(r"^USER \d+", (ROOT / "containers" / "Dockerfile").read_text(), re.M)
    for name in ("patternenhancer.def", "patternenhancer-full.def"):  # else only root can read the weights under a setuid Singularity
        assert "chmod -R a+rX /opt/patternenhancer" in (ROOT / "containers" / name).read_text()
    assert "COPY --chmod=755 weights/" in (ROOT / "containers" / "Dockerfile").read_text()


def test_pretrained_perceptual_weights_are_refused_offline(monkeypatch):
    from huggingface_hub import constants

    from patternenhancer.Engineering.losses import perceptual

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    with pytest.raises(RuntimeError, match="offline"):
        perceptual._torchvision(next(iter(perceptual._TORCHVISION)), None, True)


def test_infer_writes_one_dicom_folder_per_input_and_can_deidentify(tmp_path):
    hu = np.zeros((10, 24, 24))
    for name in ("one", "two"):
        write_series(tmp_path / name, hu, 1.6, patient=f"Rossi^{name}", SeriesDescription="thick", BurnedInAnnotation="NO")
    cli.main(["pcct", "zero-shot", "--models", "pcct-interpolation", "--output", str(tmp_path / "w")])
    weight = tmp_path / "w" / "pcct-interpolation-linear"
    cli.main(["infer", "--weight", str(weight), "--input", str(tmp_path / "one"), str(tmp_path / "two"),
              "--output", str(tmp_path / "sr"), "--device", "cpu", "--deidentify"])
    folders = sorted(p for p in (tmp_path / "sr").iterdir() if p.is_dir())
    assert len(folders) == 2 and all(f.name.startswith("ser-") and list(f.glob("*.dcm")) for f in folders)
    assert not any("Rossi" in text_of(f) for f in folders)
    assert len(list((tmp_path / "sr").glob("*.json"))) == 2


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="needs the git checkout")
def test_no_private_names_anywhere_in_tracked_files():
    """The hospital, its group and its project must not appear in the public repository (words built from parts)."""
    words = re.compile("|".join(["hum" + "anitas", "pol" + "iti" + r"\b"]), re.I)
    files = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\0")
    hits = [f for f in files if f and (ROOT / f).is_file() and words.search(f + "\n" + (ROOT / f).read_text(errors="ignore"))]
    assert not hits, hits
