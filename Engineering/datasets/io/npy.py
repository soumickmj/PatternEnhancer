import numpy as np
import torch

from . import Volume, register_format


@register_format("npy", lambda p: p.suffix.lower() == ".npy")
def npy():
    """Arrays are already (D, H, W) (or (T, D, H, W)); a 2D array becomes one slice. Unit spacing, identity affine."""

    def read(path):
        array = np.load(path)
        if array.ndim not in (2, 3, 4):
            raise ValueError(f"{path}: {array.ndim}-D array, expected 2 to 4")
        data = torch.from_numpy(array[None] if array.ndim == 2 else array)
        data = data if data.is_complex() else data.float()
        return Volume(data, np.eye(4), (1.0, 1.0, 1.0), meta={"subject": path.stem})

    def write(volume, path):
        if path.suffix != ".npy":
            path = path / f"{volume.meta['subject']}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "xb") as f:  # "x": never overwrite
            np.save(f, volume.data.cpu().numpy())
        return path

    return read, write
