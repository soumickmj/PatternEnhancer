"""`dynamic`: 3D+t data as (current time point, previous time point). Port of the pairing of DDoS/utils/datasets_dyn.py.

Sources under `root` (a glob or folder, filtered by the split CSV like `slices`):
  * TP folders: `.../TP0/vol.nii.gz`, `.../TP1/vol.nii.gz`, ... (a path part named TP<number>), ordered by the number
    (the original used an unordered set);
  * 4D files (T, D, H, W);
  * `synthetic`: every file is a static volume and the time points are made from it by recursive random elastic
    deformation (TorchIO), x_t = deform(x_(t-1)), seeded by file name and `seed`.
`static` (a folder of files named like the subject) is a scan before the series: it is the prior of the first time point.
Without it the first time point is only a prior, as in DDoS. `noncumulative`: the prior is always the first volume (the
static scan, else TP0) instead of the previous time point. Every volume is scaled by its own maximum (`x_max`, `prior_max`).
Random patches move from epoch to epoch (the engine calls `set_epoch`); `fixed=True` keeps them, for validation.
shortcut: a subject's whole series is loaded (one subject cached per worker); random access over many large subjects is slow.
"""
import collections
import re
import zlib
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from . import register_dataset
from .io import read
from .volumes import crop_or_pad, list_files, stem

TP = re.compile(r"^TP(\d+)$", re.IGNORECASE)
SYNTHETIC = {"n_timepoints": 25, "control_points": 5, "max_displacement": (5, 20, 20), "locked_borders": 2}


@register_dataset("dynamic")
class Dynamic(torch.utils.data.Dataset):
    def __init__(self, root, static=None, split_csv=None, split="train", patch_size=None, noncumulative=False,
                 synthetic=None, seed=0, fixed=False):
        self.fixed, self.epoch = fixed, torch.zeros((), dtype=torch.int64).share_memory_()  # as in Patches
        self.seed, self.noncumulative, self.cache = seed, noncumulative, collections.OrderedDict()
        self.synthetic = None if synthetic in (None, False) else SYNTHETIC | (synthetic if isinstance(synthetic, dict) else {})
        self.patch_size = (patch_size,) * 3 if isinstance(patch_size, int) else patch_size
        if self.synthetic and static:
            raise ValueError("synthetic dynamics start from the volume itself; `static` does not apply")
        files = list_files(root, split_csv, split)
        statics = {stem(f): f for f in list_files(static)} if static else {}
        groups = {}
        for f in files:
            parts = [(i, int(m.group(1))) for i, p in enumerate(f.parts) if (m := TP.match(p))]
            if parts:
                i, number = parts[0]
                groups.setdefault(Path(*f.parts[:i], *f.parts[i + 1:]), {})[number] = f
            else:
                groups[f] = None
        self.sequences, self.index = [], []
        for key, tps in groups.items():
            subject = f"{key.parent.name}_{stem(key)}" if key.parent.name else stem(key)
            partner = next((statics[n] for n in (subject, key.parent.name, stem(key)) if n in statics), None)
            if static and partner is None:
                raise FileNotFoundError(f"no static scan for {subject} in {static}")
            if self.synthetic:
                frames = self.synthetic["n_timepoints"]
            elif tps:
                frames = len(tps)
            else:
                frames = nib.load(key).shape[3]  # shortcut: 4D files must be NIfTI
            s = len(self.sequences)
            self.sequences.append({"subject": subject, "files": [tps[n] for n in sorted(tps)] if tps else key, "static": partner,
                                   "offset": 1 if partner else 0})
            total = frames + (1 if partner else 0)
            self.index += [(s, t) for t in range(1, total)]

    def set_epoch(self, epoch):
        self.epoch.fill_(epoch)

    def __len__(self):
        return len(self.index)

    def _volumes(self, s):
        if s not in self.cache:
            seq = self.sequences[s]
            if self.synthetic:
                volume = read(seq["files"])
                frames = self._deform(volume, zlib.crc32(seq["subject"].encode()) + self.seed)
            elif isinstance(seq["files"], list):
                frames = [read(f).data for f in seq["files"]]
            else:
                frames = list(read(seq["files"]).data.unbind(0))
            if seq["static"]:
                frames.insert(0, read(seq["static"]).data)
            if any(f.ndim != 3 for f in frames):
                raise ValueError(f"{seq['subject']}: every time point must be a 3D volume")
            self.cache[s] = frames
            while len(self.cache) > 1:
                self.cache.popitem(last=False)
        return self.cache[s]

    def _deform(self, volume, seed):
        import torchio as tio

        c = self.synthetic
        elastic = tio.RandomElasticDeformation(num_control_points=c["control_points"], max_displacement=tuple(c["max_displacement"]),
                                               locked_borders=c["locked_borders"])
        affine = np.diag([*volume.spacing, 1.0])  # axes are (D, H, W): displacements are in mm along them
        frames = [volume.data]
        with torch.random.fork_rng(devices=[]):  # TorchIO draws from the global generator
            torch.manual_seed(seed)
            for _ in range(c["n_timepoints"] - 1):
                frames.append(elastic(tio.ScalarImage(tensor=frames[-1][None], affine=affine)).data[0])
        return frames

    def __getitem__(self, i):
        s, t = self.index[i]
        frames, seq = self._volumes(s), self.sequences[s]
        seed = (zlib.crc32(seq["subject"].encode()) + self.seed * 1_000_003 + t) % 2**31
        x, prior = frames[t], frames[0 if self.noncumulative else t - 1]
        peaks = [v.abs().max().clamp_min(1e-12) for v in (x, prior)]
        x, prior = x / peaks[0], prior / peaks[1]
        if self.patch_size:
            shape = x.shape
            g = torch.Generator().manual_seed(seed + (0 if self.fixed else 104729 * int(self.epoch)))
            origin = [int(torch.randint(0, max(a - p, 0) + 1, (1,), generator=g)) for a, p in zip(shape, self.patch_size, strict=True)]
            window = tuple(slice(o, o + p) for o, p in zip(origin, self.patch_size, strict=True))
            x, prior = (crop_or_pad(v, [max(a, p) for a, p in zip(shape, self.patch_size, strict=True)])[window] for v in (x, prior))
        return {"x": x[None].clone(), "prior": prior[None].clone(),
                "meta": {"subject": seq["subject"], "tp": t - seq["offset"], "seed": seed, "x_max": float(peaks[0]),
                         "prior_max": float(peaks[1])}}
