import h5py
import numpy as np
import scipy.io
import torch

from . import Volume, register_format


def read_mat(path, key=None):
    """MATLAB v5 (scipy) or v7.3 (h5py, which stores arrays transposed). Without `key` the file must hold exactly one
    numeric 3D array; as for NIfTI, the third MATLAB axis becomes the first (D) axis."""
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as f:
            arrays = {k: v[()].T for k, v in f.items() if isinstance(v, h5py.Dataset)}
    else:
        arrays = {k: v for k, v in scipy.io.loadmat(path).items() if not k.startswith("__")}
    arrays = {k: np.asarray(v) for k, v in arrays.items()
              if isinstance(v, np.ndarray) and v.dtype.kind in "iufc" and v.ndim == 3}
    if key is None:
        if len(arrays) != 1:
            raise ValueError(f"{path}: pass `key`, the file holds {len(arrays)} numeric 3D arrays: {sorted(arrays)}")
        key = next(iter(arrays))
    elif key not in arrays:
        raise KeyError(f"{path}: no numeric 3D array {key!r}; found {sorted(arrays)}")
    data = torch.from_numpy(np.ascontiguousarray(np.moveaxis(arrays[key], 2, 0)))
    return Volume(data if data.is_complex() else data.float(), np.eye(4), (1.0, 1.0, 1.0),
                  meta={"subject": path.stem, "key": key})


@register_format("mat", lambda p: p.suffix.lower() == ".mat")
def mat():
    def write(volume, path):
        if path.suffix != ".mat":
            path = path / f"{volume.meta['subject']}.mat"
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        scipy.io.savemat(path, {volume.meta.get("key", "data"): np.moveaxis(volume.data.cpu().numpy(), 0, 2)})
        return path

    return read_mat, write
