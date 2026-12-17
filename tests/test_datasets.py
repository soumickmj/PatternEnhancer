import os
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from patternenhancer import ROOT
from patternenhancer.Engineering.datasets import build_dataset
from patternenhancer.Engineering.datasets.io.h5 import write_sample

IXI = Path(os.environ.get("PATTERNENHANCER_IXI") or "/nonexistent")  # folder of the IXI T1 NIfTI files


def volume(seed, shape=(12, 10, 14)):
    return np.random.default_rng(seed).random(shape).astype(np.float32) * (seed + 2) * 100  # (H, W, D) like a NIfTI


def save(path, array, zooms=(1, 1, 1)):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(array, np.diag([*zooms, 1.0])), path)


@pytest.fixture
def root(tmp_path):
    for i in range(3):
        save(tmp_path / "gt" / f"sub{i}.nii.gz", volume(i), (0.9, 0.8, 5.0))
    return tmp_path


def test_splits_of_ixi():
    for name, counts in (("ixi-t1", (406, 70, 105)), ("ixi-t2", (403, 70, 104))):
        table = pd.read_csv(ROOT / "Cargo" / "splits" / f"{name}.csv")
        assert tuple(int(table[c].notna().sum()) for c in ("train", "val", "test")) == counts
        assert not set(table.train.dropna()) & set(table.test.dropna())


def test_slices_range_scaling_crop_size_and_meta(root):
    ds = build_dataset({"type": "slices", "root": str(root / "gt"), "slices": [2, 6], "crop": [16, 8], "size": 32})
    assert len(ds) == 3 * 4
    item = ds[0]
    assert item["x"].shape == (1, 32, 32) and item["meta"]["slice"] == 2 and item["meta"]["subject"] == "sub0"
    whole = torch.from_numpy(volume(0)).movedim(2, 0)
    assert item["meta"]["x_max"] == pytest.approx(float(whole.max()))
    plain = build_dataset({"type": "slices", "root": str(root / "gt")})
    assert len(plain) == 3 * 14 and max(plain[i]["x"].max() for i in range(14)) == pytest.approx(1.0)  # own volume maximum
    assert plain[3]["x"].shape == (1, 12, 10) and torch.allclose(plain[3]["x"][0], whole[3] / whole.max())
    assert torch.allclose(plain[3]["meta"]["spacing"], torch.tensor([0.9, 0.8]))
    assert build_dataset({"type": "slices", "root": str(root / "gt"), "size": 24})[0]["meta"]["spacing"][0] == pytest.approx(0.9 * 12 / 24)
    mid = build_dataset({"type": "slices", "root": str(root / "gt"), "mid_n": 4})
    assert [mid[i]["meta"]["slice"] for i in range(4)] == [5, 6, 7, 8]
    assert len(build_dataset({"type": "slices", "root": str(root / "gt"), "mid_per": 0.5})) == 3 * 7
    batch = next(iter(DataLoader(ds, batch_size=4)))  # meta must collate
    assert batch["x"].shape == (4, 1, 32, 32) and batch["meta"]["slice"].tolist() == [2, 3, 4, 5]


def test_slices_hu_mu_and_complex(root):
    hu = build_dataset({"type": "slices", "root": str(root / "gt"), "units": "hu", "slices": [0, 1]})
    assert torch.allclose(hu[0]["x"][0], torch.from_numpy(volume(0)).movedim(2, 0)[0])
    from patternenhancer.Engineering.physics.ct import hu2mu

    mu = build_dataset({"type": "slices", "root": str(root / "gt"), "units": "mu", "slices": [0, 1]})
    assert torch.allclose(mu[0]["x"], hu2mu(hu[0]["x"]))
    save(root / "c" / "z.nii.gz", volume(0) + 1j * volume(1))
    z = build_dataset({"type": "slices", "root": str(root / "c")})[0]
    assert z["x"].dtype == torch.cfloat and z["x"].abs().max() <= 1.0 + 1e-6


def test_split_csv_and_stable_seeds(root):
    pd.DataFrame({"train": ["sub0", "sub2"], "val": ["sub1", None]}).to_csv(root / "split.csv", index=False)
    train = build_dataset({"type": "slices", "root": str(root / "gt"), "split_csv": str(root / "split.csv"), "split": "train"})
    val = build_dataset({"type": "slices", "root": str(root / "gt"), "split_csv": str(root / "split.csv"), "split": "val"})
    assert {m["meta"]["subject"] for m in map(train.__getitem__, range(len(train)))} == {"sub0", "sub2"}
    assert val[0]["meta"]["subject"] == "sub1"
    everything = build_dataset({"type": "slices", "root": str(root / "gt")})
    only2 = build_dataset({"type": "slices", "root": str(root / "gt" / "sub2*")})
    assert only2[5]["meta"]["seed"] == everything[2 * 14 + 5]["meta"]["seed"]  # does not depend on the file list
    other = build_dataset({"type": "slices", "root": str(root / "gt" / "sub2*"), "seed": 1})
    assert other[5]["meta"]["seed"] != only2[5]["meta"]["seed"]
    with pytest.raises(FileNotFoundError):
        build_dataset({"type": "slices", "root": str(root / "none*")})


def test_patches_are_windows_of_the_volume_and_seeded_by_epoch(root):
    config = {"type": "patches", "root": str(root / "gt"), "patch_size": [4, 5, 6], "per_volume": 3, "seed": 3}
    ds = build_dataset(config)
    assert len(ds) == 9
    item = ds[4]
    o = item["meta"]["origin"]
    whole = torch.from_numpy(volume(1)).movedim(2, 0)
    want = whole[o[0]:o[0] + 4, o[1]:o[1] + 5, o[2]:o[2] + 6] / whole.max()
    assert item["x"].shape == (1, 4, 5, 6) and torch.allclose(item["x"][0], want)
    assert torch.equal(build_dataset(config)[4]["x"], item["x"])  # same (seed, epoch): same patch
    ds.set_epoch(1)
    assert not torch.equal(ds[4]["x"], item["x"]) and ds[4]["meta"]["seed"] != item["meta"]["seed"]
    fixed = build_dataset(config | {"fixed": True})
    first = fixed[4]["x"]
    fixed.set_epoch(5)
    assert torch.equal(fixed[4]["x"], first)
    assert len({tuple(ds[j]["meta"]["origin"].tolist()) for j in range(3)}) > 1  # patches of a volume differ
    big = build_dataset(config | {"patch_size": 16})  # larger than the volume: padded
    assert big[0]["x"].shape == (1, 16, 16, 16)


def test_pairs_x0_from_the_other_folder(root):
    for i in range(3):
        save(root / "lr" / f"sub{i}.nii", volume(i) * 0.5 + 10)  # other extension, same name
    ds = build_dataset({"type": "pairs", "input": str(root / "lr"), "gt": str(root / "gt"), "slices": [1, 2]})
    item = ds[1]
    assert item["x0"].shape == item["x"].shape
    gt, lr = (torch.from_numpy(a).movedim(2, 0) for a in (volume(1), volume(1) * 0.5 + 10))
    assert item["meta"]["x_max"] == pytest.approx(float(gt.max())) and item["meta"]["x0_max"] == pytest.approx(float(lr.max()))
    assert torch.allclose(item["x0"][0], lr[1] / lr.max()) and torch.allclose(item["x"][0], gt[1] / gt.max())
    patches = build_dataset({"type": "pairs", "mode": "patches", "input": str(root / "lr"), "gt": str(root / "gt"), "patch_size": 4})
    assert patches[0]["x0"].shape == (1, 4, 4, 4)
    (root / "lr" / "sub2.nii").unlink()
    with pytest.raises(FileNotFoundError, match="sub2"):
        build_dataset({"type": "pairs", "input": str(root / "lr"), "gt": str(root / "gt")})


def dynamic_files(root):
    frames = [volume(t, (6, 7, 8)) for t in range(4)]
    for t, f in enumerate(frames):
        save(root / "tp" / f"TP{t}" / "subA.nii.gz", f)
    save(root / "static" / "subA.nii.gz", volume(9, (6, 7, 8)))
    save(root / "four" / "subB.nii.gz", np.stack(frames, axis=-1))
    return [torch.from_numpy(f).movedim(2, 0) for f in frames]


def test_dynamic_previous_time_point_and_noncumulative(tmp_path):
    frames = dynamic_files(tmp_path)
    ds = build_dataset({"type": "dynamic", "root": str(tmp_path / "tp")})
    assert len(ds) == 3  # TP0 is only a prior
    for k in range(3):
        item = ds[k]
        assert item["meta"]["tp"] == k + 1
        assert torch.allclose(item["x"][0], frames[k + 1] / frames[k + 1].max())
        assert torch.allclose(item["prior"][0], frames[k] / frames[k].max())
        assert item["meta"]["prior_max"] == pytest.approx(float(frames[k].max()))
    non = build_dataset({"type": "dynamic", "root": str(tmp_path / "tp"), "noncumulative": True})
    assert torch.allclose(non[2]["prior"][0], frames[0] / frames[0].max())
    static = build_dataset({"type": "dynamic", "root": str(tmp_path / "tp"), "static": str(tmp_path / "static")})
    assert len(static) == 4 and static[0]["meta"]["tp"] == 0
    scan = torch.from_numpy(volume(9, (6, 7, 8))).movedim(2, 0)
    assert torch.allclose(static[0]["prior"][0], scan / scan.max()) and torch.allclose(static[0]["x"][0], frames[0] / frames[0].max())
    assert torch.allclose(static[1]["prior"][0], frames[0] / frames[0].max())
    four = build_dataset({"type": "dynamic", "root": str(tmp_path / "four")})
    assert len(four) == 3 and torch.allclose(four[1]["prior"][0], frames[1] / frames[1].max())
    patch = build_dataset({"type": "dynamic", "root": str(tmp_path / "four"), "patch_size": 4})[0]
    assert patch["x"].shape == patch["prior"].shape == (1, 4, 4, 4)


def test_dynamic_synthetic_is_seeded_and_moves(tmp_path):
    save(tmp_path / "s" / "static.nii.gz", volume(1, (10, 24, 24)), (3, 1, 1))
    config = {"type": "dynamic", "root": str(tmp_path / "s"), "seed": 2, "synthetic": {"n_timepoints": 4}}
    ds = build_dataset(config)
    assert len(ds) == 3
    a = [ds[k] for k in range(3)]
    b = [build_dataset(config)[k] for k in range(3)]
    assert all(torch.equal(p["x"], q["x"]) for p, q in zip(a, b, strict=True))  # reproducible without the global RNG
    assert all(not torch.allclose(p["x"], p["prior"]) for p in a)
    assert torch.equal(a[1]["prior"], a[0]["x"] * a[0]["meta"]["x_max"] / a[1]["meta"]["prior_max"])  # recursive: x_t becomes the next prior
    other = build_dataset(config | {"seed": 3})
    assert not torch.equal(other[0]["x"], a[0]["x"])


def test_fastmri_and_measurements(tmp_path):
    g = torch.Generator().manual_seed(0)
    (tmp_path / "fm").mkdir()
    for name, coils in (("mc", 3), ("sc", 0)):
        k = torch.randn(4, coils, 20, 16, dtype=torch.cfloat, generator=g) if coils else torch.randn(4, 20, 16, dtype=torch.cfloat, generator=g)
        with h5py.File(tmp_path / "fm" / f"{name}.h5", "w") as f:
            f["kspace"] = k.numpy()
            f["reconstruction_rss"] = torch.rand(4, 12, 12).numpy()
            f.attrs["max"] = 2.0
    with h5py.File(tmp_path / "fm" / "test.h5", "w") as f:  # a test file: no target, with a mask
        f["kspace"] = torch.randn(2, 2, 20, 16, dtype=torch.cfloat).numpy()
        f["mask"] = (np.arange(16) % 2 == 0) | (abs(np.arange(16) - 7.5) < 5)
    ds = build_dataset({"type": "fastmri", "root": str(tmp_path / "fm"), "slices": [1, 3]})
    assert len(ds) == 5  # the test file has two slices, only slice 1 is in [1, 3)
    items = {ds[i]["meta"]["subject"]: ds[i] for i in range(len(ds))}
    assert all("y" not in items[k] and items[k]["x"].shape == (1, 12, 12) and items[k]["x"].is_complex() for k in ("mc", "sc"))
    assert items["mc"]["params"]["coil_maps"].shape == (3, 12, 12) and "params" not in items["sc"]
    assert items["mc"]["meta"]["x_max"] == 2.0
    assert "x" not in items["test"] and items["test"]["y"].shape == (2, 20, 16) and items["test"]["meta"]["x_max"] > 0
    assert items["test"]["params"]["mask"].shape == (1, 20, 16) and not items["test"]["y"][..., 1].any()
    cropped = build_dataset({"type": "fastmri", "root": str(tmp_path / "fm" / "mc.h5"), "size": 8})[0]
    assert cropped["x"].shape == (1, 8, 8)
    sample = {"x": torch.rand(1, 8, 8), "y": torch.randn(2, 8, 8, dtype=torch.cfloat), "params": {"mask": torch.rand(8, 8) > 0.5}}
    write_sample(tmp_path / "ms" / "a.h5", sample, {"subject": "a", "scale": 2.0, "skip": [1, 2]}, spacing=(1.0, 1.0, 1.0))
    item = build_dataset({"type": "measurements", "root": str(tmp_path / "ms")})[0]
    assert torch.equal(item["y"], sample["y"]) and torch.equal(item["params"]["mask"], sample["params"]["mask"])
    assert set(item["meta"]) == {"subject", "scale", "seed", "spacing"}
    assert next(iter(DataLoader(build_dataset({"type": "measurements", "root": str(tmp_path / "ms")}), batch_size=1)))["y"].shape == (1, 2, 8, 8)


@pytest.mark.skipif(not IXI.is_dir(), reason="IXI copy not available")
def test_slices_read_ixi():
    ds = build_dataset({"type": "slices", "root": str(IXI / "*.nii.gz"), "split_csv": "ixi-t1", "split": "test",
                        "mid_n": 4, "crop": [256, 256], "size": 128})
    assert len(ds) >= 4
    item = ds[0]
    assert item["x"].shape == (1, 128, 128) and 0 <= item["x"].min() and 0.1 < item["x"].max() <= 1
    assert item["meta"]["subject"].startswith("IXI") and item["meta"]["x_max"] > 1


def test_shuffle_by_volume_visits_everything_and_stays_in_the_cache():
    from patternenhancer.Engineering.datasets.datamodule import ShuffleByVolume

    files = [f for f in range(6) for _ in range(10)]
    order = list(ShuffleByVolume(files, window=2))
    assert sorted(order) == list(range(60)) and order != list(range(60))
    assert all(len({files[i] for i in order[k:k + 20]}) == 2 for k in (0, 20, 40))


def test_persistent_workers_see_the_new_epoch(tmp_path):
    import numpy as np
    from torch.utils.data import DataLoader

    from patternenhancer.Engineering.datasets import build_dataset

    np.save(tmp_path / "a.npy", np.random.rand(20, 20, 20).astype("float32"))
    data = build_dataset({"type": "patches", "root": str(tmp_path), "patch_size": 4, "per_volume": 3})
    loader = DataLoader(data, num_workers=1, persistent_workers=True)
    first = [b["meta"]["origin"].tolist() for b in loader]
    data.set_epoch(1)
    assert [b["meta"]["origin"].tolist() for b in loader] != first
