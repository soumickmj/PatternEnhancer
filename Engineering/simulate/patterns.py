"""Sampling patterns: a pattern config and a seed give the operator's per-sample parameters.

varden1d, varden2d, varden2d-v0, uniform, centre and highfreq are ported from MRUnder (CartesianUndersampling/*.py,
Copyright 2019 Mario Breitkopf, Soumick Chatterjee & OvGU:ESF:MEMoRIAL). Changed: random draws come from a generator,
impossible fractions are refused instead of looping for ever, and highfreq reaches its fraction (the original floored the
PDF height to zero after one step and returned only the centre lines).

Masks act on the last two axes of the image; the axes before them (depth, time) share one mask, see `dynamic`.
`fraction` is the part of k-space that is sampled. The ported random masks stop at the first draw at or under it.
"""
from functools import lru_cache

import numpy as np
import torch

from patternenhancer import ROOT

PATTERNS = {}


def register_pattern(name):
    def wrap(function):
        PATTERNS[name] = function
        return function

    return wrap


def make_pattern(config, shape, seed):
    """`config` is {"type": <name>, **arguments}; `shape` is the image size. Returns unbatched operator parameters."""
    generator = torch.Generator().manual_seed(int(seed))
    return _make(config, tuple(shape), generator)


def _make(config, shape, generator):
    config = dict(config)
    name = config.pop("type")
    if name not in PATTERNS:
        raise KeyError(f"unknown pattern {name!r}; known: {', '.join(sorted(PATTERNS))}")
    for key in ("fraction", "centre"):
        if key in config and not 0 < config[key] < 1:
            raise ValueError(f"{key} must be between 0 and 1, not {config[key]}")
    return PATTERNS[name](shape, generator, **config)


def fixture(name):
    """Legacy MRUnder pattern. Those masks were drawn without seeds, so the files are the only record of them."""
    with np.load(ROOT / "Cargo" / "masks" / f"{name}.npz") as f:
        return {k: f[k] for k in f.files}


def _mask(mask, shape):
    """(H, W) -> (1, ..., H, W) with one axis of size 1 for each image axis before the last two."""
    return {"mask": torch.from_numpy(np.ascontiguousarray(mask)).float().reshape(*[1] * (len(shape) - 1), *shape[-2:])}


def _rand(generator, *shape):
    return torch.rand(shape, generator=generator, dtype=torch.float64).numpy()


def _check_reach(centre, widest, fraction):
    """`centre` and `widest` are the smallest and the largest fraction a density can give."""
    if centre > fraction:
        raise ValueError(f"the fully sampled centre alone is {centre:.2%} of k-space, more than the {fraction:.2%} asked for")
    if widest < fraction:
        raise ValueError(f"this density samples {widest:.2%} of k-space at most, less than the {fraction:.2%} asked for")


@register_pattern("choice")
def _choice(shape, generator, patterns):
    """One of several patterns for each sample, for a model that must handle them all. They must suit the same operator."""
    i, seed = torch.randint(2**31, (2,), generator=generator).tolist()
    return make_pattern(patterns[i % len(patterns)], shape, seed)


@register_pattern("which")
def _which(shape, generator, n):
    """For the operator `one-of`."""
    return {"which": torch.randint(n, (), generator=generator)}


@register_pattern("fixture")
def _fixture(shape, generator, name):
    f = fixture(name)
    if "om" in f:
        samples = 2 * shape[-1]
        if shape[-1] != shape[-2] or len(f["om"]) % samples or not np.allclose(f["om"][samples - 1], -f["om"][0]):
            raise ValueError(f"trajectory {name} does not have {samples} samples per spoke, as an image of {shape[-2:]} needs")
        return {"om": torch.from_numpy(f["om"].T.copy()).float()}
    if f["mask"].shape != tuple(shape[-2:]):
        raise ValueError(f"mask {name} is {f['mask'].shape}, the image is {shape[-2:]}")
    return _mask(f["mask"], shape)


# ---- lines along one axis. axis 0: whole rows, 1: whole columns, 2: both, with half the budget each ----

def _centre_lines(n):
    """MRUnder's 8 fully sampled lines."""
    lines = np.zeros(n, bool)
    lines[round(n / 2 - n / round(n / 4)):round(n / 2 + n / round(n / 4))] = True
    return lines


def _from_lines(shape, axis, lines):
    """`lines(n)` gives the sampled lines of an axis of length n."""
    h, w = shape[-2:]
    mask = np.zeros((h, w), bool)
    if axis in (0, 2):
        mask[lines(h)] = True
    if axis in (1, 2):
        mask[:, lines(w)] = True
    return _mask(mask, shape)


def _density_lines(shape, generator, fraction, axis, density, width, shrink):
    """Keep the lines where one fixed draw is under `density(n, width)`, narrowing the density until `fraction` is met."""
    n = max(shape[-2:]) if axis == 2 else shape[-2:][axis]
    fraction = fraction / 2 if axis == 2 else fraction
    _check_reach(_centre_lines(n).mean(), np.maximum(density(n, width), _centre_lines(n)).mean(), fraction)
    draw, kept = _rand(generator, n), 1.0
    while kept > fraction:
        chosen = draw < density(n, width)
        kept = (chosen | _centre_lines(n)).mean()
        width = shrink(width)

    def lines(m):  # the shorter axis takes the middle of the longer one
        return chosen[(n - m) // 2:(n - m) // 2 + m] | _centre_lines(m)

    return _from_lines(shape, axis, lines)


@register_pattern("varden1d")
def _varden1d(shape, generator, fraction, amplitude=0.5, axis=0):
    def density(n, sigma):
        return amplitude * np.exp(-((np.arange(n) - n // 2) ** 2) / (2 * sigma**2)) if sigma else np.zeros(n)

    width = (max(shape[-2:]) if axis == 2 else shape[-2:][axis]) // 2
    return _density_lines(shape, generator, fraction, axis, density, width, lambda s: np.floor(0.95 * s))


@register_pattern("highfreq")
def _highfreq(shape, generator, fraction, amplitude=0.5, axis=0):
    def density(n, height):
        return height * ((np.arange(n) - n // 2 + 1) / (n // 2)) ** 2

    return _density_lines(shape, generator, fraction, axis, density, amplitude, lambda height: 0.95 * height)


@register_pattern("uniform")
def _uniform(shape, generator, step, axis=0):
    """Every `step`-th line from line 0, and 9 centre lines. Deterministic; the fraction follows from `step`."""
    def lines(n):
        kept = np.zeros(n, bool)
        kept[n // 2 - n // (n // 4) - 1:n // 2 + n // (n // 4)] = True
        kept[::step] = True
        return kept

    return _from_lines(shape, axis, lines)


def _low_lines(n, centre):
    """fastMRI's fully sampled block: round(n * centre) lines."""
    low = round(n * centre)
    lines = np.zeros(n, bool)
    lines[(n - low + 1) // 2:(n - low + 1) // 2 + low] = True
    return lines, low


@register_pattern("equispaced")
def _equispaced(shape, generator, accel, centre=0.08, axis=1):
    """fastMRI `EquispacedMaskFractionFunc`: the spacing outside the centre is widened so that the total is n / accel."""
    def lines(n):
        kept, low = _low_lines(n, centre)
        _check_reach(low / n, 1, 1 / accel)
        if low * accel < n:
            spacing = accel * (low - n) / (low * accel - n)
            offset = int(torch.randint(0, round(spacing), (), generator=generator))
            kept[np.around(np.arange(offset, n - 1, spacing)).astype(int)] = True
        return kept

    return _from_lines(shape, axis, lines)


@register_pattern("random")
def _random(shape, generator, accel, centre=0.08, axis=1):
    """Uniformly random lines and a fully sampled centre (fastMRI `RandomMaskFunc`), with exactly round(n / accel) lines."""
    def lines(n):
        kept, low = _low_lines(n, centre)
        _check_reach(low / n, 1, 1 / accel)
        rest = np.flatnonzero(~kept)
        kept[rest[torch.randperm(len(rest), generator=generator)[:max(0, round(n / accel) - low)].numpy()]] = True
        return kept

    return _from_lines(shape, axis, lines)


# ---- points ----

@register_pattern("centre")
def _centre(shape, generator, fraction, keep="square"):
    """Only the centre, as large as fits in `fraction`. keep: "square", "ratio" (the image's aspect ratio) or "percent"
    (the same number of lines off every side)."""
    h, w = shape[-2:]

    def margins(i):
        if keep == "ratio":
            return i, int((w - round((h - 2 * i) * (w / h))) / 2)
        if keep == "percent":
            return i, i
        if keep == "square":
            return i + max(h - w, 0) // 2, i + max(w - h, 0) // 2
        raise ValueError(f"keep={keep!r} is not square, ratio or percent")

    i = 0
    while (h - 2 * margins(i)[0]) * (w - 2 * margins(i)[1]) > fraction * h * w:
        i += 1
    top, left = margins(i)
    if 2 * top >= h or 2 * left >= w:
        raise ValueError(f"nothing is left of k-space at fraction={fraction}")
    mask = np.zeros((h, w), bool)
    mask[top:h - top, left:w - left] = True
    return _mask(mask, shape)


def _radius2(shape):
    """Squared distance from the centre of k-space, with each axis scaled to [-1, 1)."""
    h, w = shape[-2:]
    return (np.arange(h)[:, None] * (2 / h) - 1) ** 2 + (np.arange(w)[None] * (2 / w) - 1) ** 2


@register_pattern("varden2d")
def _varden2d(shape, generator, fraction, amplitude=0.5, centre=0.005):
    """Gaussian density and a fully sampled disc with a `centre` part of k-space."""
    r2, width, kept = _radius2(shape), 2.0, 1.0
    disc = r2 <= 4 * centre / np.pi

    def density():
        return amplitude * np.exp(-4 * np.log(2) * r2 / width**2)

    _check_reach(disc.mean(), np.maximum(disc, density()).mean(), fraction)
    while kept > fraction:
        mask = disc | (_rand(generator, *r2.shape) < density())
        kept, width = mask.mean(), 0.99 * width
    return _mask(mask, shape)


@register_pattern("varden2d-v0")
def _varden2d_v0(shape, generator, fraction):
    """The old MRUnder Gauss mask: a narrow Gaussian of height 1.3 that fills a disc of about 20 pixels, and a wide one."""
    h, w = shape[-2:]
    d2 = (np.arange(h)[:, None] - h // 2) ** 2 + (np.arange(w)[None] - w // 2) ** 2
    inner, outer, kept = 1.3 * np.exp(-d2 / (2 * 5000 / (2 * np.pi))), 1e6 / (2 * np.pi), 1.0

    def density():
        return np.maximum(inner, 0.6 * np.exp(-d2 / (2 * outer)))

    _check_reach(np.minimum(inner, 1).mean(), np.minimum(density(), 1).mean(), fraction)
    while kept > fraction:
        mask = _rand(generator, h, w) < density()
        kept, outer = mask.mean(), 0.95 * outer
    return _mask(mask, shape)


@register_pattern("poisson")
def _poisson(shape, generator, fraction, centre=0.005, slope=4.0, pool=None):
    """Variable-density Poisson disc with exactly round(fraction * H * W) samples: no two samples outside the fully sampled
    disc are closer than a distance that grows from the centre to the edge of k-space by the factor 1 + `slope`.

    `pool=n` takes one of n fixed masks, each drawn at its first use and then kept in memory, for training."""
    # shortcut: dart throwing in Python, 0.3 s for 128 x 128 and 0.4 to 1.5 s for 256 x 256; use `pool` in a long training
    if pool:
        return dict(_pooled_poisson(tuple(shape), int(torch.randint(pool, (), generator=generator)), fraction, centre, slope))
    h, w = shape[-2:]
    r2, target = _radius2(shape), round(fraction * h * w)
    disc = r2 <= 4 * centre / np.pi
    _check_reach(disc.mean(), 1, fraction)
    order = torch.randperm(h * w, generator=generator).tolist()
    growth = 1 + slope * np.sqrt(r2)

    def throw(scale):
        distance = scale * growth
        reach = int(distance.max())
        apart2 = np.arange(-reach, reach + 1)[:, None] ** 2 + np.arange(-reach, reach + 1)[None] ** 2
        taken, blocked = disc.copy(), disc.copy()
        for index in order:
            i, j = divmod(index, w)
            if blocked[i, j]:
                continue
            taken[i, j] = True
            d = distance[i, j]
            top, left, n = max(i - int(d), 0), max(j - int(d), 0), int(d) + 1
            near = blocked[top:i + n, left:j + n]
            near |= apart2[reach + top - i:, reach + left - j:][:near.shape[0], :near.shape[1]] < d * d
        return taken

    low, high = 0.0, np.sqrt(1 / fraction)  # at `low` everything is taken, at `high` too little
    for _ in range(10):
        middle = (low + high) / 2
        low, high = (middle, high) if throw(middle).sum() >= target else (low, middle)
    mask = throw(low)
    outside = np.flatnonzero(mask & ~disc)
    surplus = int(mask.sum()) - target
    mask.flat[outside[torch.randperm(len(outside), generator=generator)[:surplus].numpy()]] = False
    return _mask(mask, shape)


@lru_cache(maxsize=256)
def _pooled_poisson(shape, seed, *density):
    return _poisson(shape, torch.Generator().manual_seed(seed), *density)


@register_pattern("dynamic")
def _dynamic(shape, generator, frame):
    """A different mask of pattern `frame` for each time point of an image (T, ..., H, W)."""
    masks = [_make(frame, shape[1:], generator) for _ in range(shape[0])]
    if "mask" not in masks[0]:
        raise ValueError("no operator takes a trajectory or views per frame: put the frames on the batch axis instead")
    return {"mask": torch.stack([m["mask"] for m in masks], 1)}


# ---- trajectories and CT views ----

def _spokes(kind):
    @register_pattern(kind)
    def pattern(shape, generator, spokes, offset=0.0):
        from patternenhancer.Engineering.physics.nufft import radial_trajectory

        return {"om": radial_trajectory(max(shape[-2:]), spokes, kind, offset)}


_spokes("golden-angle")
_spokes("equidistant")


@register_pattern("spiral")
def _spiral(shape, generator, arms, turns=8.0, offset=0.0):
    from patternenhancer.Engineering.physics.nufft import spiral_trajectory

    return {"om": spiral_trajectory(max(shape[-2:]), arms, turns, offset)}


def _views(kind):
    @register_pattern(kind)
    def pattern(shape, generator, n_angles, arc, **selection):
        """Angles in degrees of the selected ones of `n_angles` views over `arc` degrees; see `physics.ct.select_views`."""
        from patternenhancer.Engineering.physics.ct import select_views

        views = select_views(n_angles, arc, kind, generator=generator, **selection)
        return {"angles": views * (arc / n_angles)}


for _kind in ("full", "sparse-view", "limited-angle", "limited-view"):
    _views(_kind)
