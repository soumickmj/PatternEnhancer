"""Datasets on files of volumes: `slices` (2D) and `patches` (3D). `pairs` (pairs.py) is either one with a second folder.

Common to all of them: file list from a glob or folder (`root`) filtered by a split CSV (NCC1701 style: columns
train/val/test, substring match on the file name), reading through `io.read` with a small per-worker volume cache, and
seeds that depend only on the file name, the dataset seed and the item, never on the file list.
"""
import collections
import glob
import re
import zlib
from pathlib import Path

import pandas as pd
import torch

from patternenhancer import ROOT

from ..physics.fft import centre_crop, centre_pad, resize
from . import register_dataset
from .io import read

IMAGES = ("x", "x0", "prior")
SUFFIXES = (".nii", ".nii.gz", ".npy", ".mat", ".h5")


def stem(path):
    return re.sub(r"\.(nii\.gz|nii|npy|mat|h5)$", "", Path(path).name)


def list_files(root, split_csv=None, split="train"):
    """`root` is a glob (it may match DICOM series folders) or a folder searched for NIfTI/npy/mat/h5 files.
    `split_csv` is a path, or the name of a file in Cargo/splits (for example "ixi-t1")."""
    root = str(root)
    if glob.has_magic(root):
        files = [Path(p) for p in glob.glob(root, recursive=True)]
    elif Path(root).is_dir():
        files = [p for p in Path(root).rglob("*") if p.is_file() and p.name.lower().endswith(SUFFIXES)]
    else:
        files = [Path(root)]
    files = sorted(files)
    if split_csv:
        table = Path(split_csv) if Path(split_csv).exists() else ROOT / "Cargo" / "splits" / f"{split_csv}.csv"
        names = list(pd.read_csv(table)[split].dropna())
        files = [f for f in files if any(re.search(rf"(?<!\d){re.escape(n)}(?!\d)", f.name) for n in names)]
    if not files:
        raise FileNotFoundError(f"no files for {root!r}" + (f" in split {split!r} of {split_csv}" if split_csv else ""))
    return files


def match(files, input_root):
    """For each ground-truth file the file of the same name (any of the extensions) in `input_root`."""
    index = {}
    for f in list_files(input_root):
        if stem(f) in index:
            raise ValueError(f"{input_root}: two files called {stem(f)}")
        index[stem(f)] = f
    missing = [f.name for f in files if stem(f) not in index]
    if missing:
        raise FileNotFoundError(f"{len(missing)} ground-truth files without an input of the same name, e.g. {missing[:3]}")
    return [index[stem(f)] for f in files]


def crop_or_pad(x, size, fill=0.0):
    """Centre crop or pad with `fill` the last `len(size)` axes."""
    for d, n in zip(range(-len(size), 0), size, strict=True):
        if x.shape[d] != n:
            x = centre_crop(x, (n,), (d,)) if x.shape[d] > n else centre_pad(x - fill, (n,), (d,)) + fill
    return x


def depth(path):
    if path.name.lower().endswith((".nii", ".nii.gz")):  # header only
        import nibabel as nib

        return nib.load(path).shape[2]
    return len(read(path).data)


class Source(torch.utils.data.Dataset):
    """`units`: "max" scales each volume by its own maximum (MRI, ground truth in [0, 1], `meta["x_max"]` keeps the factor),
    "hu" leaves HU alone, "mu" converts HU to attenuation (1/mm) with `physics.ct.hu2mu`. `input_root` adds `x0`
    from the file of the same name there, `prior_root` adds `prior` in the same way: a second contrast of the subject on the same
    grid, scaled by its own maximum (`meta["prior_max"]`). `cache_size` volumes are kept per worker.
    `augment`: random flips along every axis, and quarter turns of square 2D images, the same for x, x0 and prior; a function of the
    item's seed and the epoch. The simulation comes afterwards, so the sampling pattern does not turn with the image."""

    def __init__(self, root, input_root=None, split_csv=None, split="train", units="max", seed=0, cache_size=4,
                 prior_root=None, augment=False):
        if units not in ("max", "hu", "mu"):
            raise ValueError(f"units={units!r} is not one of max, hu, mu")
        self.files = list_files(root, split_csv, split)
        self.partners = {key: match(self.files, folder) for key, folder in (("x0", input_root), ("prior", prior_root)) if folder}
        self.augment = augment
        self.epoch = torch.zeros((), dtype=torch.int64).share_memory_()  # persistent workers must see it change
        self.units, self.seed, self.cache_size = units, seed, cache_size
        self.fill = -1000.0 if units == "hu" else 0.0  # padding is air
        self.cache = collections.OrderedDict()

    def __getstate__(self):
        return self.__dict__ | {"cache": collections.OrderedDict()}

    def set_epoch(self, epoch):
        self.epoch.fill_(epoch)

    def _augment(self, item, axes):
        """Flip and turn every image of the item in the same way."""
        epoch = 0 if getattr(self, "fixed", False) else int(self.epoch)
        g = torch.Generator().manual_seed((item["meta"]["seed"] * 31 + 104729 * epoch) % 2**63)
        images = [k for k in IMAGES if k in item]
        flips = [a for a in axes if torch.rand((), generator=g) < 0.5]
        square = len(axes) == 2 and all(item[k].shape[-1] == item[k].shape[-2] for k in images)
        turns = int(torch.randint(0, 4, (), generator=g)) if square else 0
        for k in images:
            item[k] = torch.rot90(item[k].flip(flips), turns, (-2, -1)).clone()
        if turns % 2:
            item["meta"]["spacing"] = item["meta"]["spacing"].flip(0)
        return item

    def item_seed(self, file, salt=0):
        return (zlib.crc32(self.files[file].name.encode()) + self.seed * 1_000_003 + salt) % 2**31

    def _read(self, path, key):
        volume = read(path)
        data = volume.data
        if data.ndim != 3:
            raise ValueError(f"{path}: {tuple(data.shape)}; this dataset needs 3D volumes")
        if self.units == "max":
            peak = data.abs().max().clamp_min(1e-12)
            data = data / peak
        else:
            peak = torch.tensor(1.0)
            if self.units == "mu":
                from ..physics.ct import hu2mu  # written separately; imported only when needed

                data = hu2mu(data).clamp(min=0)  # padding below -1000 HU
        return {key: data, f"{key}_max": float(peak), "spacing": torch.tensor(volume.spacing, dtype=torch.float32)}

    def load(self, i):
        if i not in self.cache:
            volume = self._read(self.files[i], "x")
            for key, files in self.partners.items():
                other = self._read(files[i], key)
                if len(other[key]) != len(volume["x"]):
                    raise ValueError(f"{files[i]}: {len(other[key])} slices, but {self.files[i].name} has {len(volume['x'])}")
                volume |= other | {"spacing": volume["spacing"]}
            self.cache[i] = volume
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return self.cache[i]


@register_dataset("slices")
class Slices(Source):
    """2D slices along the first axis. Which: `slices=[first, last)`, or the middle `mid_n` slices, or the middle fraction
    `mid_per`, else all. Then `crop` (centre crop or pad to [H, W]) and/or `size` (bilinear resize to [H, W])."""

    def __init__(self, root, slices=None, mid_n=None, mid_per=None, crop=None, size=None, **kwargs):
        super().__init__(root, **kwargs)
        self.crop, self.size = _pair(crop), _pair(size)
        self.index = []
        for f, path in enumerate(self.files):
            n = depth(path)
            if slices:
                chosen = range(max(slices[0], 0), min(slices[1], n))
            elif mid_n or mid_per:
                count = min(n, mid_n or max(1, round(n * mid_per)))
                chosen = range((n - count) // 2, (n - count) // 2 + count)
            else:
                chosen = range(n)
            self.index += [(f, s) for s in chosen]

    def __len__(self):
        return len(self.index)

    def volume_of_items(self):
        return [f for f, _ in self.index]

    def _prepare(self, image):
        scale = 1.0
        if self.crop:
            image = crop_or_pad(image, self.crop, self.fill)
        if self.size:
            scale = self.size[0] / image.shape[-2]
            image = resize(image[None], self.size, "bilinear")[0]
        return image, scale

    def __getitem__(self, i):
        f, s = self.index[i]
        volume = self.load(f)
        item = {"meta": {"subject": stem(self.files[f]), "slice": s, "seed": self.item_seed(f, s), "x_max": volume["x_max"]}}
        for key in reversed(IMAGES):  # x last: the spacing is that of x
            if key in volume:
                image, scale = self._prepare(volume[key][s][None].clone())
                item[key] = image
                item["meta"][f"{key}_max"] = volume[f"{key}_max"]
        item["meta"]["spacing"] = volume["spacing"][1:] / scale
        return self._augment(item, (-2, -1)) if self.augment else item


@register_dataset("patches")
class Patches(Source):
    """`per_volume` random 3D patches of `patch_size` from each volume (zero-padded when it is smaller). The origins are a
    function of (seed, file, patch number, epoch); the engine calls `set_epoch` each epoch. `fixed=True` ignores the epoch,
    for validation.
    `meta["origin"]` is the corner of the patch. shortcut: uniform origins, no foreground bias."""

    def __init__(self, root, patch_size=64, per_volume=8, fixed=False, **kwargs):
        super().__init__(root, **kwargs)
        self.patch_size = (patch_size,) * 3 if isinstance(patch_size, int) else tuple(patch_size)
        self.per_volume, self.fixed = per_volume, fixed

    def __len__(self):
        return len(self.files) * self.per_volume

    def volume_of_items(self):
        return [i // self.per_volume for i in range(len(self))]

    def __getitem__(self, i):
        f, j = divmod(i, self.per_volume)
        volume = self.load(f)
        if wrong := [k for k in IMAGES if k in volume and volume[k].shape != volume["x"].shape]:
            raise ValueError(f"{self.files[f].name}: {wrong[0]} and x differ in shape; use `slices` with `size` for resolution changes")
        seed = self.item_seed(f, j + (0 if self.fixed else 104729 * int(self.epoch)))
        g = torch.Generator().manual_seed(seed)
        shape = volume["x"].shape
        origin = [int(torch.randint(0, max(s - p, 0) + 1, (1,), generator=g)) for s, p in zip(shape, self.patch_size, strict=True)]
        item = {"meta": {"subject": stem(self.files[f]), "seed": seed, "origin": torch.tensor(origin),
                         "x_max": volume["x_max"], "spacing": volume["spacing"]}}
        window = tuple(slice(o, o + p) for o, p in zip(origin, self.patch_size, strict=True))
        for key in IMAGES:
            if key in volume:
                size = [max(s, p) for s, p in zip(shape, self.patch_size, strict=True)]
                item[key] = crop_or_pad(volume[key], size, self.fill)[window][None].clone()
                item["meta"][f"{key}_max"] = volume[f"{key}_max"]
        return self._augment(item, (-3, -2, -1)) if self.augment else item


def _pair(size):
    return None if size is None else ((size, size) if isinstance(size, int) else tuple(size))
