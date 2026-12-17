"""`fastmri`: slices of fastMRI HDF5 files (single- or multi-coil, train/val/test).

Image, coil maps and k-space share one matrix. fastMRI oversamples the readout (H), and its k-space is larger than the images.
  fully sampled files (no `mask`)  x: the complex image cropped to `size` (default that of the file's reconstruction), for the
      simulator to undersample. Multi-coil: the coil images combined with ESPIRiT maps, which are in `params["coil_maps"]`.
  files with a mask  y: k-space (coils, H, W) without the readout oversampling, and `params`: the mask and, for several
      coils, the maps. The phase-encode axis (W) stays as measured: undersampled k-space cannot be cropped in image space.
Everything is divided by the maximum of the volume's reconstruction (the file's `max` attribute, else computed), or
without a reconstruction by the peak of the slice's own root-sum-of-squares image (`meta["x_max"]`).
ESPIRiT takes about 3 s (8 coils) to 10 s (15 coils) per 320 x 320 slice on a CPU: the maps of the last `cached_maps` slices are
kept per worker, so a set that fits needs them once. shortcut: they are not kept on disk.
"""
import collections
import zlib

import h5py
import torch

from ..physics.fft import fftc, ifftc
from . import register_dataset
from .volumes import crop_or_pad, list_files, stem

TARGETS = ("reconstruction_rss", "reconstruction_esc")


def coil_maps(y):
    """ESPIRiT maps (B, coils, *spatial) from the largest fully sampled centre of `y`, up to 24 samples per axis."""
    from ..physics.multicoil import espirit

    sampled = (y != 0).any(1).all(0)  # samples that every slice has
    for calib in range(min(24, *sampled.shape), 7, -1):
        if sampled[tuple(slice(n // 2 - calib // 2, n // 2 - calib // 2 + calib) for n in sampled.shape)].all():
            return espirit(y, calib=calib)
    raise ValueError(f"coil maps need a fully sampled centre of at least 8 samples per axis; k-space is {tuple(y.shape)}")


@register_dataset("fastmri")
class FastMRI(torch.utils.data.Dataset):
    def __init__(self, root, split_csv=None, split="train", slices=None, size=None, seed=0, cached_maps=64):
        self.files, self.seed = list_files(root, split_csv, split), seed
        self.size = (size, size) if isinstance(size, int) else size
        self.maps, self.cached_maps = collections.OrderedDict(), cached_maps
        self.index, self.peaks = [], {}
        for f, path in enumerate(self.files):
            with h5py.File(path, "r") as h:
                n = h["kspace"].shape[0]
                target = next((h[k] for k in TARGETS if k in h), None)
                if target is not None:
                    self.peaks[f] = float(h.attrs["max"]) if "max" in h.attrs else float(target[()].max())
            first, last = slices if slices else (0, n)
            self.index += [(f, s) for s in range(max(first, 0), min(last, n))]

    def __getstate__(self):
        return self.__dict__ | {"maps": collections.OrderedDict()}

    def __len__(self):
        return len(self.index)

    def _coil_maps(self, i, y):
        if i not in self.maps:
            self.maps[i] = coil_maps(y[None])[0]
            while len(self.maps) > self.cached_maps:
                self.maps.popitem(last=False)
        return self.maps[i]

    def __getitem__(self, i):
        f, s = self.index[i]
        path = self.files[f]
        with h5py.File(path, "r") as h:
            y = torch.from_numpy(h["kspace"][s]).to(torch.cfloat)
            y = y[None] if y.ndim == 2 else y
            shape = next((h[k].shape[-2:] for k in TARGETS if k in h), (320, 320))
            mask = torch.from_numpy(h["mask"][()]).float() if "mask" in h else None
            acquisition = str(h.attrs.get("acquisition", ""))
        size = tuple(self.size or (min(a, b) for a, b in zip(shape, y.shape[-2:])))
        images, params = ifftc(y), {}
        peak = self.peaks.get(f) or float(crop_or_pad(images.abs().square().sum(0).sqrt(), size).max().clamp_min(1e-12))
        images = crop_or_pad(images / peak, size if mask is None else (size[0], y.shape[-1]))
        y = fftc(images) if mask is None else fftc(images) * mask  # exactly 0 where nothing was measured
        if len(y) > 1:
            params["coil_maps"] = self._coil_maps(i, y)
        item = {"meta": {"subject": stem(path), "slice": s, "acquisition": acquisition, "x_max": peak,
                         "seed": (zlib.crc32(path.name.encode()) + self.seed * 1_000_003 + s) % 2**31}}
        if mask is None:
            item["x"] = (params["coil_maps"].conj() * images).sum(0, keepdim=True) if params else images
        else:
            item["y"], params["mask"] = y, mask.expand(1, *y.shape[-2:]).clone()
        return item | ({"params": params} if params else {})
