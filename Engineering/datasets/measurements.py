"""`measurements`: our HDF5 samples (`io.h5.write_sample`, also what `patternenhancer simulate` writes), as stored: x, y, x0,
prior, params. One item per file, or per slice when the file holds a stack of 2D samples (`slices_first` in its meta).
`meta` keeps the stored scalars and strings, plus subject, seed and spacing."""
import json
import zlib

import h5py
import torch

from . import register_dataset
from .io.h5 import read_sample
from .volumes import list_files, stem


@register_dataset("measurements")
class Measurements(torch.utils.data.Dataset):
    def __init__(self, root, split_csv=None, split="train", seed=0):
        self.files, self.seed = list_files(root, split_csv, split), seed
        self.index = []
        for f, path in enumerate(self.files):
            with h5py.File(path, "r") as h:
                stacked = json.loads(h.attrs["meta"]).get("slices_first")
                self.index += [(f, s) for s in range(len(h["x0"]))] if stacked else [(f, None)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        f, s = self.index[i]
        path = self.files[f]
        sample = read_sample(path, () if s is None else s)
        stored, spacing = sample.pop("meta"), sample.pop("spacing")
        sample.pop("affine")
        meta = {k: v for k, v in stored.items() if isinstance(v, int | float | str | bool)}
        meta.setdefault("subject", stem(path))
        meta.setdefault("seed", (zlib.crc32(path.name.encode()) + self.seed * 1_000_003) % 2**31)
        if s is not None:
            meta |= {"slice": s, "seed": stored["seeds"][s]}
        if spacing:
            meta["spacing"] = torch.tensor(spacing, dtype=torch.float32)
        return sample | {"meta": meta}
