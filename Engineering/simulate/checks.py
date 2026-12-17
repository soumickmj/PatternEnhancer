"""Checks run on every simulated set. Each takes (simulator, its output, the noise-free measurements) and returns what it
measured; a value outside its limits raises `CheckFailed`, so that a wrong operator or pattern never reaches a training set."""
import math
import warnings

import torch

from patternenhancer.Engineering.physics.ct import ParallelBeam

from .noise import noise_sigma
from .patterns import fixture

# The ported line densities move in steps of several lines, so they stop well under the fraction; the others are closer.
TOLERANCE = {"varden1d": 0.25, "highfreq": 0.25}


class CheckFailed(RuntimeError):
    pass


def _limit(name, value, low, high):
    if not low <= value <= high:
        raise CheckFailed(f"{name} is {value:.4g}, allowed is {low:.4g} to {high:.4g}")
    return value


def adjointness(simulator, out, clean):
    """<Ax, u> = <x, A*u>, with u the measurements times random positive weights (ASTRA's pair only matches on smooth data)."""
    physics, x, y = simulator.physics, out["x"], out["y"]
    if getattr(physics, "legacy_scale", False):
        return {}  # takes a magnitude, so it is not linear
    u = y * torch.rand(y.shape, device=y.device, generator=torch.Generator(y.device).manual_seed(0))
    left = torch.vdot(physics.A(x).flatten().to(torch.cfloat), u.flatten().to(torch.cfloat))
    right = torch.vdot(x.flatten().to(torch.cfloat), physics.A_adjoint(u).flatten().to(torch.cfloat))
    return {"adjoint_error": _limit("the relative adjoint error", float((left - right).abs() / left.abs()), 0, 5e-3)}


def sampling(simulator, out, clean):
    """What the pattern sampled against what its config asked for: part of k-space, part of the views, or spokes
    (for a spiral: samples per pixel)."""
    if not simulator.pattern or "which" in out["params"]:
        return {}
    config, params, shape = simulator.pattern, out["params"], out["x"].shape[2:]
    config = config.get("frame", config)
    if "mask" in params:
        requested = (config["fraction"] if "fraction" in config else 1 / config["accel"] if "accel" in config else
                     fixture(config["name"])["mask"].mean() if "name" in config else None)
        achieved, step = [float(m.mean()) for m in params["mask"]], 1 / min(shape[-2:])
    elif "angles" in params:
        n, kept = config["n_angles"], params["angles"].shape[-1]
        requested = (1 / config["every"] if "every" in config else config["degrees"] / config["arc"] if "degrees" in config
                     else len(config["indices"]) / n if config.get("indices") else config.get("count", n) / n)
        achieved, step = [kept / n], 1 / n
    elif "spokes" in config:
        requested, achieved, step = config["spokes"], [params["om"].shape[-1] / (2 * max(shape[-2:]))], 0
    else:
        requested, achieved = None, [params["om"].shape[-1] / math.prod(shape[-2:])]
    if requested is None:
        return {"sampled": min(achieved)}  # fixed by the pattern's rule, for example every 4th line
    slack = TOLERANCE.get(config["type"], 0.05) * requested + step if "mask" in params else step
    for value in (min(achieved), max(achieved)):
        _limit(f"the sampled part of {config['type']}", value, requested - slack, requested + slack)
    return {"requested": float(requested), "sampled": min(achieved)}


def scaling(simulator, out, clean):
    """The initial image of noise-free measurements predicts measurements of their size. Two exceptions: the back-projection weighs
    the views of a limited arc as if they covered the whole arc, and a truncated detector leaves a bright rim around its field of
    view (measured for 300 and 250 of the 511 pixels of pd-unet-fan: 1.39 and 1.84)."""
    physics, config = simulator.physics, simulator.pattern or {}
    predicted = physics.A(physics.init(clean))
    scale = float(torch.vdot(clean.flatten(), predicted.to(clean.dtype).flatten()).real / clean.abs().square().sum())
    high = 1.25 * (config["arc"] / config["degrees"] if "degrees" in config else 1)
    if isinstance(physics, ParallelBeam) and clean[:, :, [0, -1]].abs().amax() > 0.05 * clean.abs().amax():
        high *= 2
    if getattr(physics, "legacy_dcf", None) == "shifted":
        # the ramp one sample off centre over-weights the image by 1.38 (a smooth blob) to 1.64 (an IXI slice), with any number of
        # spokes: there is no one factor to allow
        high = math.inf
        warnings.warn(f"legacy_dcf 'shifted' over-weights the image: x0 is {scale:.3g} times the measurable scale", stacklevel=2)
    return {"x0_scale": _limit("the scale of x0", scale / getattr(physics, "gain", 1), 0.8, high),
            "x0_mean_over_x_mean": float(out["x0"].abs().mean() / out["x"].abs().mean())}


def round_trip(simulator, out, clean):
    """The noise-free simulation against the model's operator on the ground truth, and the noise on top of it."""
    mismatch = _relative(clean, simulator.physics.A(out["x"]))
    found = {"model_mismatch": _limit("the mismatch of simulation and model operator", mismatch, 0, 0.05),
             "noise_level": _relative(out["y"], clean)}
    snr, mask = None if simulator.legacy else (simulator.noise or {}).get("snr_db"), getattr(simulator.physics, "mask", None)
    if snr is not None:
        samples = torch.ones(()) if mask is None else mask
        samples = samples.expand(clean.shape).flatten(1).sum(1).tolist()
        wanted = math.sqrt(sum(n * noise_sigma(x, snr) ** 2 for n, x in zip(samples, out["x"])))
        _limit("the noise relative to the one asked for", float((out["y"] - clean).norm()) / wanted, 0.8, 1.2)
    return found


def _relative(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


CHECKS = (adjointness, sampling, scaling, round_trip)


@torch.no_grad()
def run_checks(simulator, out):
    """{measured quantity: value} for one output of the simulator."""
    for key in ("x", "y", "x0"):
        if not torch.isfinite(torch.view_as_real(out[key]) if out[key].is_complex() else out[key]).all():
            raise CheckFailed(f"{key} has values that are not finite")
    clean = simulator.measure(out["x"])
    if not clean.any():
        return {}  # slices without any signal
    return {k: v for check in CHECKS for k, v in check(simulator, out, clean).items()}
