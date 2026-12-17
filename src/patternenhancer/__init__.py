"""PatternEnhancer: one framework for undersampled reconstruction and super-resolution of MRI and CT.

The code lives in NCC1701-style top-level folders (Bridge, Engineering, ...). In a wheel they are
shipped inside this package; in a source checkout they sit at the repository root, so the path is extended.
"""
import os as _os
from pathlib import Path as _Path

__version__ = "0.1.0"

_repo = _Path(__file__).resolve().parents[2]
ROOT = _repo if (_repo / "Bridge").is_dir() else _Path(__file__).resolve().parent
if ROOT == _repo:
    __path__.append(str(_repo))

# One folder for every download. Here, because huggingface_hub reads its settings when it is imported.
if _cache := _os.environ.get("PATTERNENHANCER_CACHE"):
    if "HF_HOME" not in _os.environ:
        _os.environ.setdefault("HF_HUB_CACHE", str(_Path(_cache, "huggingface")))
        _os.environ.setdefault("HF_XET_CACHE", str(_Path(_cache, "xet")))  # the downloader writes here as well
    _os.environ.setdefault("TORCH_HOME", str(_Path(_cache, "torch")))
