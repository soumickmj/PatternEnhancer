"""Architecture registry: each model declares, next to its code, what it can do."""
from dataclasses import dataclass, field

from patternenhancer.utils.discover import import_all

from .setting import AXES, Setting


@dataclass(frozen=True)
class Capability:
    """Allowed values per axis (empty = any). `needs_physics` models are called as net(x0, y=y, physics=physics)."""

    modality: tuple = ()
    task: tuple = ()
    dim: tuple = ("2d",)
    sampling: tuple = ()
    domain: tuple = ("image",)
    dtype: tuple = ("real",)
    coils: tuple = ("single", "multi")  # of the data: networks see the coil-combined image
    needs_physics: bool = False
    memory: str = "low"  # low | medium | high, for 3D planning

    def supports(self, setting: Setting):
        return all(getattr(setting, a) is None or not getattr(self, a) or getattr(setting, a) in getattr(self, a)
                   for a in AXES)


@dataclass(frozen=True)
class Arch:
    name: str
    factory: object
    capability: Capability
    paper: str = ""
    model_ids: dict = field(default_factory=dict)  # legacy NCC1701 --modelID -> constructor arguments


_ARCHS: dict[str, Arch] = {}


def register(name, capability, paper="", model_ids=None):
    def wrap(factory):
        if name in _ARCHS and _ARCHS[name].factory.__qualname__ != factory.__qualname__:
            raise ValueError(f"architecture {name!r} is registered twice")
        _ARCHS[name] = Arch(name, factory, capability, paper, model_ids or {})
        return factory

    return wrap


def architectures():
    """All registered architectures; imports every package in Bridge/WarpDrives once."""
    from .. import WarpDrives

    import_all(WarpDrives)
    return dict(_ARCHS)


def get_arch(name):
    """Look up by name or by legacy NCC1701 modelID. Returns (Arch, constructor arguments of that ID)."""
    archs = architectures()
    if str(name) in archs:
        return archs[str(name)], {}
    for arch in archs.values():
        for model_id, kwargs in arch.model_ids.items():
            if str(model_id) == str(name):
                return arch, dict(kwargs)
    raise KeyError(f"unknown architecture {name!r}; known: {', '.join(sorted(archs))}")


def build_model(name, **kwargs):
    arch, defaults = get_arch(name)
    return arch.factory(**{**defaults, **kwargs})
