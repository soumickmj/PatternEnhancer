"""HDF5: our own sample files (attribute `patternenhancer`) and fastMRI files (dataset `kspace`).

Our file is one sample: datasets `x`, `y`, `x0`, `prior`, group `params` (mask, angles, om, coil_maps, ...), `affine`,
`spacing`, and the attribute `meta` (JSON). Complex arrays are stored natively. Tensors are stored as given, so a sample
written without batch dimension is read back without one.
"""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import numpy as np
import torch

from ...physics.fft import centre_crop, ifftc
from . import Volume, register_format

ARRAYS = ("x", "y", "x0", "prior")
VERSION = 1


def _to_numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _json_default(value):
    if torch.is_tensor(value) or isinstance(value, np.ndarray):
        return _to_numpy(value).tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot store {type(value).__name__} in meta")


def write_sample(path, sample, meta=None, affine=None, spacing=None):
    """`sample`: {"x", "y", "x0", "prior": tensor, "params": {name: tensor}}, any subset. Refuses to overwrite."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "x") as f:
        f.attrs["patternenhancer"] = VERSION
        f.attrs["meta"] = json.dumps(meta or {}, default=_json_default)
        for key in ARRAYS:
            if sample.get(key) is not None:
                f.create_dataset(key, data=_to_numpy(sample[key]), compression="gzip")
        params = f.create_group("params")
        for key, value in (sample.get("params") or {}).items():
            params.create_dataset(key, data=_to_numpy(value))
        if affine is not None:
            f["affine"] = np.asarray(affine, float)
        if spacing is not None:
            f["spacing"] = np.asarray(spacing, float)
    return path


def read_sample(path, index=()):
    """The inverse of `write_sample`: {"x", ..., "params", "meta", "affine", "spacing"} with tensors.
    `index` picks one entry of the first axis of every array and parameter, without reading the rest."""
    with h5py.File(path, "r") as f:
        sample = {k: torch.as_tensor(f[k][index]) for k in ARRAYS if k in f}
        sample["params"] = {k: torch.as_tensor(v[index]) for k, v in f["params"].items()}
        sample["meta"] = json.loads(f.attrs["meta"])
        sample["affine"] = f["affine"][()] if "affine" in f else None
        sample["spacing"] = tuple(f["spacing"][()]) if "spacing" in f else ()
    return sample


def _is_ours(path):
    return path.is_file() and path.suffix.lower() in (".h5", ".hdf5") and h5py.is_hdf5(path) and _has(path, "attr", "patternenhancer")


def _has(path, kind, name):
    with h5py.File(path, "r") as f:
        return name in (f.attrs if kind == "attr" else f)


@register_format("h5", _is_ours)
def patternenhancer_h5():
    def read(path):
        s = read_sample(path)
        data = s["x"] if "x" in s else s["x0"]
        extra = {k: s[k] for k in ("y", "x0", "prior") if k in s and s[k] is not data} | s["params"]
        return Volume(data, s["affine"], s["spacing"], meta={"subject": path.stem, **s["meta"]}, extra=extra)

    def write(volume, path):
        if path.suffix not in (".h5", ".hdf5"):
            path = path / f"{volume.meta.get('subject', 'sample')}.h5"
        sample = {"x": volume.data} | {k: volume.extra[k] for k in ARRAYS if k in volume.extra}
        sample["params"] = {k: v for k, v in volume.extra.items() if k not in ARRAYS}
        return write_sample(path, sample, volume.meta, volume.affine, volume.spacing)

    return read, write


def _fastmri_header(text):
    """Scanner, spacing (D, H, W) and image matrix (H, W) from the ismrmrd XML in fastMRI files (namespace-agnostic). The
    readout, x in ISMRMRD, is the H axis of the arrays."""
    root = ET.fromstring(text)

    def find(path):
        node = root.find("/".join(f"{{*}}{p}" for p in path.split("/")))
        return None if node is None else node.text

    recon = [float(find(f"encoding/reconSpace/{k}/{d}") or 1) for k in ("fieldOfView_mm", "matrixSize") for d in "zxy"]
    fov, matrix = recon[:3], recon[3:]
    return ({"scanner": find("acquisitionSystemInformation/systemModel") or "",
             "vendor": find("acquisitionSystemInformation/systemVendor") or ""},
            tuple(f / m for f, m in zip(fov, matrix, strict=True)), tuple(int(m) for m in matrix[1:]))


def _fastmri_accepts(path):
    return path.is_file() and path.suffix.lower() in (".h5", ".hdf5") and h5py.is_hdf5(path) and _has(path, "key", "kspace")


@register_format("fastmri", _fastmri_accepts)
def fastmri():
    """Volume.data is the stored reconstruction (rss, else esc), or the root-sum-of-squares of the zero-filled images, cropped
    to the image matrix of the header, when there is none. `extra["y"]` is k-space as (slices, coils, H, W); single-coil files get one coil. Read only."""

    def read(path):
        with h5py.File(path, "r") as f:
            kspace = torch.from_numpy(f["kspace"][()]).to(torch.cfloat)
            kspace = kspace[:, None] if kspace.ndim == 3 else kspace
            target = next((f[k][()] for k in ("reconstruction_rss", "reconstruction_esc") if k in f), None)
            header, spacing, matrix = (_fastmri_header(f["ismrmrd_header"][()]) if "ismrmrd_header" in f else
                                       ({}, (1.0, 1.0, 1.0), kspace.shape[-2:]))
            extra = {"y": kspace} | ({"mask": torch.from_numpy(f["mask"][()]).bool()} if "mask" in f else {})
            meta = {"subject": path.name.removesuffix(".h5"), "acquisition": str(f.attrs.get("acquisition", ""))} | header
        if target is not None:
            data = torch.from_numpy(target).float()
        else:
            data = ifftc(kspace).abs().square().sum(1).sqrt()
            data = centre_crop(data, [m if 1 < m < n else n for m, n in zip(matrix, data.shape[-2:])], (-2, -1))
        return Volume(data, np.diag([*spacing, 1.0]), tuple(spacing), meta=meta, extra=extra)

    def write(volume, path):
        raise NotImplementedError("fastMRI files are read only; write our .h5 (patternenhancer_h5) instead")

    return read, write
