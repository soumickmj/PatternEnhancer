"""`pairs`: legacy precomputed inputs. `input` and `gt` are folders with files of the same names; the item has `x0` from
the input and `x` from the ground truth, each scaled by its own volume maximum (`meta["x0_max"]`, `meta["x_max"]`)."""
from . import register_dataset
from .volumes import Patches, Slices


@register_dataset("pairs")
def pairs(input, gt, mode="slices", **kwargs):
    """`mode` is "slices" or "patches"; the other arguments are those of that dataset."""
    if mode not in ("slices", "patches"):
        raise ValueError(f"mode={mode!r} is not slices or patches")
    return (Slices if mode == "slices" else Patches)(root=gt, input_root=input, **kwargs)
