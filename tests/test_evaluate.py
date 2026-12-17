import json

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from scipy.ndimage import gaussian_filter
from scipy.stats import wilcoxon

from patternenhancer.Bridge import cli
from patternenhancer.TenForward import complexity, evaluate, reproduction

N, SLICES = 8, 12
RNG = np.random.default_rng(1)


def save(path, array):
    nib.save(nib.Nifti1Image(np.moveaxis(array, 0, 2).astype(np.float32), np.eye(4)), path)


@pytest.fixture
def study(tmp_path):
    """8 subjects, ground truth plus predictions of method A (small error) and B (larger)."""
    for sub in ("gt", "a", "b"):
        (tmp_path / sub).mkdir()
    for i in range(N):
        gt = gaussian_filter(RNG.random((SLICES, 24, 24)), 1.5)
        gt = (gt - gt.min()) / np.ptp(gt)
        save(tmp_path / "gt" / f"s{i}.nii.gz", gt)
        save(tmp_path / "a" / f"s{i}.nii.gz", gt + 0.02 * RNG.standard_normal(gt.shape))
        save(tmp_path / "b" / f"s{i}.nii.gz", gt + 0.06 * RNG.standard_normal(gt.shape))
    pd.DataFrame({"subject": [f"s{i}" for i in range(N)], "scanner": ["x", "y"] * (N // 2),
                  "contrast": ["T1"] * 4 + ["T2"] * 4}).to_csv(tmp_path / "meta.csv", index=False)
    return tmp_path


def test_evaluate_command(study, capsys):
    out = study / "out"
    cli.main(["evaluate", "--pred", str(study / "a"), "--gt", str(study / "gt"), "--meta", str(study / "meta.csv"),
              "--by", "scanner,contrast", "--compare", str(study / "b"), "--output", str(out)])
    per = pd.read_csv(out / "per_subject.csv")
    assert len(per) == N and {"ssim", "psnr", "rmse", "nrmse", "scanner"} <= set(per.columns)
    assert per["rmse"].between(0.01, 0.03).all()  # sigma 0.02 noise
    summary = pd.read_csv(out / "summary.csv")
    row = summary[(summary.by == "scanner") & (summary.group == "x") & (summary.metric == "ssim")].iloc[0]
    assert row.n_subjects == N // 2 and row["median"] == pytest.approx(per[per.scanner == "x"].ssim.median())
    assert row.q25 <= row["median"] <= row.q75
    comparison = pd.read_csv(out / "comparison.csv")
    assert (comparison.n_subjects == N).all()  # subjects, not N * SLICES
    ssim_row = comparison[comparison.metric == "ssim"].iloc[0]
    assert ssim_row.median_difference > 0  # A beats B
    assert ssim_row.p == pytest.approx(wilcoxon(per.ssim.values - evaluate.evaluate_folder(study / "b", study / "gt").ssim.values).pvalue)
    assert (comparison.p_holm >= comparison.p).all()
    info = json.loads((out / "metrics.json").read_text())
    assert "sigma 1.5" in info["metrics"]["ssim"] and info["data_range"] == "maximum of the ground truth"
    assert (out / "box_ssim_scanner.png").stat().st_size > 0


def test_refuses_too_few_subjects(study):
    frame = evaluate.evaluate_folder(study / "a", study / "gt")
    with pytest.raises(SystemExit, match="at least 6"):
        evaluate.compare(frame.head(5), frame.head(5), ["ssim"])


def test_missing_ground_truth_and_meta(study):
    (study / "gt" / "s3.nii.gz").unlink()
    with pytest.raises(SystemExit, match="no ground truth for: s3"):
        evaluate.evaluate_folder(study / "a", study / "gt")
    frame = pd.DataFrame({"subject": ["s0", "zz"]})
    with pytest.raises(SystemExit, match="zz"):
        evaluate.attach_meta(frame, study / "meta.csv")


def test_holm():
    assert evaluate.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert evaluate.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_complex_volumes_get_magnitude_and_phase_metrics(tmp_path):
    gt = (RNG.random((SLICES, 24, 24)) + 1) * np.exp(1j * RNG.uniform(-3, 3, (SLICES, 24, 24)))
    row = evaluate.subject_metrics(torch.tensor(gt * np.exp(0.2j)), torch.tensor(gt), 2.0)
    assert row["phase_rmse"] == pytest.approx(0.2) and row["mag_ssim"] == pytest.approx(1)


def test_figures(tmp_path):
    x = RNG.random((SLICES, 24, 24))
    evaluate.panel(x, x + 0.1, x, tmp_path / "p.png")
    frame = pd.DataFrame({"ssim": RNG.random(10), "scanner": ["a", "b"] * 5})
    evaluate.boxplot(frame, "ssim", "scanner", tmp_path / "b.png")
    assert (tmp_path / "p.png").stat().st_size > 0 and (tmp_path / "b.png").stat().st_size > 0


def test_profile_counts():
    net = torch.nn.Sequential(torch.nn.Conv2d(1, 4, 3, padding=1), torch.nn.Conv2d(4, 1, 1))
    result = complexity.profile(net, (1, 1, 8, 8), repeats=2)
    assert result["parameters"] == (1 * 4 * 9 + 4) + (4 + 1)
    assert result["macs"] == 8 * 8 * 4 * 9 + 8 * 8 * 4  # one MAC per weight and output pixel
    assert result["seconds"] > 0 and result["peak_memory_mb"] is None


def test_reproduction_table(tmp_path):
    rows = reproduction.load()
    assert len({r["id"] for r in rows}) == len(rows) >= 24
    assert all((r["status"] == "not run") == (r["observed"] is None) for r in rows)
    from patternenhancer.Engineering.metrics import LEGACY_SSIM
    assert {r["ssim_definition"] for r in rows} - {None} <= set(LEGACY_SSIM)
    reproduced = next(r for r in rows if r["tolerance"].get("abs") and r["status"] == "not run")
    retrained = next(r for r in rows if "sd" in r["tolerance"] and r["metric"] == "ssim")
    csv_ok, csv_bad = tmp_path / "ok.csv", tmp_path / "bad.csv"
    pd.DataFrame({"subject": "ab", "ssim": [reproduced["target"] + 0.004] * 2, "mag_ssim": 1.0, "psnr": 1.0}).to_csv(csv_ok, index=False)
    pd.DataFrame({"subject": "ab", "ssim": [reproduced["target"] - 0.01] * 2}).to_csv(csv_bad, index=False)
    filled = {r["id"]: r for r in reproduction.fill(rows, {reproduced["id"]: csv_ok})}
    assert filled[reproduced["id"]]["status"] == "met"
    changed = [r["id"] for r in rows if filled[r["id"]] != r]
    assert changed == [reproduced["id"]]
    assert reproduction.fill(rows, {reproduced["id"]: csv_bad})[rows.index(reproduced)]["status"] == "not met"
    with pytest.raises(ValueError, match="standard deviation"):
        reproduction.fill(rows, {retrained["id"]: csv_ok})
    retrained["tolerance"]["sd"] = 0.01
    assert reproduction.fill(rows, {retrained["id"]: csv_ok})[rows.index(retrained)]["status"] in ("met", "not met")
    with pytest.raises(KeyError):
        reproduction.fill(rows, {"nope": csv_ok})
    reproduction.save(rows, tmp_path / "t.yaml")
    assert yaml.safe_load((tmp_path / "t.yaml").read_text()) == rows


def test_compare_uses_one_ssim_for_both_folders(study):
    """A thin volume in the first folder only: equal predictions must have equal SSIM."""
    for folder in ("gt", "a"):
        save(study / folder / "thin.nii.gz", RNG.random((5, 24, 24)))
    for i in range(N):
        (study / "b" / f"s{i}.nii.gz").write_bytes((study / "a" / f"s{i}.nii.gz").read_bytes())
    cli.main(["evaluate", "--pred", str(study / "a"), "--gt", str(study / "gt"), "--compare", str(study / "b"), "--output", str(study / "o")])
    table = pd.read_csv(study / "o" / "comparison.csv").set_index("metric")
    assert table.loc["ssim", "n_subjects"] == N and table.loc["ssim", "median_difference"] == 0
