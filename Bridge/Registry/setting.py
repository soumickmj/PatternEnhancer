"""A task is one point on a small set of independent axes; everything in the registry is matched on it."""
from dataclasses import asdict, dataclass, field, fields

AXES = {
    "modality": ("mri", "ct"),
    "task": ("recon", "sr", "denoise", "moco"),
    "dim": ("2d", "3d", "2d+t", "3d+t"),
    # "image" = the measurement is itself an image (SR degradations)
    "sampling": ("cartesian", "radial", "spiral", "stack-of-stars", "parallel", "fan", "cone", "image"),
    "domain": ("image", "dual", "kspace", "sinogram"),
    "dtype": ("real", "complex"),
    "coils": ("single", "multi"),
}
PATTERNS = (
    "varden1d", "varden2d", "uniform", "equispaced", "random", "poisson", "centre", "highfreq",  # Cartesian masks
    "golden-angle", "equidistant", "spiral",  # non-Cartesian
    "sparse-view", "limited-angle", "limited-view", "truncated", "full",  # CT views
    "kspace-truncation", "image-resample", "slice-thickening", "mtf-blur",  # SR
    "motion", "none",
)
# How costly it is to move a weight along an axis: ranks fine-tunable weights, same modality and domain first.
_COST = {"modality": 16, "domain": 8, "task": 6, "dim": 6, "dtype": 4, "sampling": 3, "coils": 2, "pattern": 1}


@dataclass(frozen=True)
class Setting:
    """Unset (None) axes mean "any" in a query and "not applicable" on a card."""

    modality: str | None = None
    task: str | None = None
    dim: str | None = None
    sampling: str | None = None
    pattern: str | None = None
    domain: str | None = None
    dtype: str | None = None
    coils: str | None = None
    # fraction, accel, spokes, sparsity, factor, anatomy, scanner, mask_file, view_indices, seed, ...
    params: dict = field(default_factory=dict, hash=False)

    def __post_init__(self):
        for axis, allowed in {**AXES, "pattern": PATTERNS}.items():
            value = getattr(self, axis)
            if value is not None and value not in allowed:
                raise ValueError(f"{axis}={value!r} is not one of {allowed}")

    @classmethod
    def from_dict(cls, d):
        """Known axes are taken as they are; any other key is a parameter."""
        d = dict(d or {})
        names = {f.name for f in fields(cls)} - {"params"}
        params = {**d.pop("params", {}), **{k: d.pop(k) for k in list(d) if k not in names}}
        return cls(**d, params=params)

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if v not in (None, {})}

    def matches(self, query):
        """True if every axis and parameter set in `query` has the same value here."""
        axes = all(getattr(query, a) in (None, getattr(self, a)) for a in _COST)
        return axes and all(self.params.get(k) == v for k, v in query.params.items())

    def distance(self, other):
        cost = sum(c for a, c in _COST.items()
                   if None not in (getattr(self, a), getattr(other, a)) and getattr(self, a) != getattr(other, a))
        keys = self.params.keys() & other.params.keys()
        return cost + 0.1 * sum(self.params[k] != other.params[k] for k in keys)
