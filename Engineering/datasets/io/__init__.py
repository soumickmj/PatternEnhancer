"""Readers and writers. Every format gives the same `Volume`; writing needs the volume that was read."""
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch

from patternenhancer.utils.discover import import_all

FORMATS = {}  # name -> (accepts(path) -> bool, read(path) -> Volume, write(volume, path) -> written path)


@dataclass
class Volume:
    """`data` is (D, H, W), or (T, D, H, W); H and W are the in-plane axes in the file's own order."""

    data: torch.Tensor
    affine: object = None  # 4x4, of the file's own axis order
    spacing: tuple = ()  # (D, H, W) in mm
    format: str = ""
    meta: dict = field(default_factory=dict)  # subject, modality, scanner, kernel, slice thickness, ...
    extra: dict = field(default_factory=dict)  # measurements: y, mask, angles, coil_maps
    source: object = None  # what the writer needs to write in the input's format

    def with_data(self, data):
        return replace(self, data=data)


def register_format(name, accepts):
    def wrap(module_functions):
        read, write = module_functions()
        FORMATS[name] = (accepts, read, write)
        return module_functions

    return wrap


def _formats():
    import_all(sys.modules[__name__])
    return FORMATS


def read(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    for name, (accepts, reader, _) in _formats().items():
        if accepts(path):
            volume = reader(path)
            volume.format = name
            return volume
    raise ValueError(f"no reader for {path}; known formats: {', '.join(FORMATS)}")


def write(volume, path, **options):
    """Write in the format the volume was read from. Returns the path written; never overwrites the input.
    `options` go to the writer (DICOM: `deidentify=True`)."""
    return _formats()[volume.format][2](volume, Path(path), **options)
