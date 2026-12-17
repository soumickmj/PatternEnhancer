"""Run an engine on a whole volume: slice by slice for 2D networks, blended patches for 3D ones."""
import itertools
import math
import warnings
from dataclasses import replace
from fractions import Fraction

import numpy as np
import torch


@torch.inference_mode()
def reconstruct_slices(engine, volume, batch_size=8, prior=None):
    """`volume` (D, H, W) of initial images. The volume maximum is kept for models that were normalised by it. `prior`: volume on
    the same grid for networks with a second input."""
    peak = volume.abs().max()
    out = []
    for i, chunk in enumerate(volume.split(batch_size)):
        batch = {"x0": chunk[:, None].to(engine.device), "y": None, "meta": {"x0_max": peak.expand(len(chunk))}}
        if prior is not None:
            batch["prior"] = prior.split(batch_size)[i][:, None].to(engine.device)
        out.append(engine.reconstruct(batch)[:, 0].cpu())
    return torch.cat(out)


def _starts(size, patch, step):
    return sorted({*range(0, size - patch + 1, step), size - patch})


def _hann(patch):
    weight = torch.ones(patch)
    for axis, p in enumerate(patch):
        ramp = torch.hann_window(p + 2, periodic=False)[1:-1] + 1e-3
        weight *= ramp.reshape([-1 if i == axis else 1 for i in range(3)])
    return weight


@torch.inference_mode()
def reconstruct_patches(engine, volume, patch, overlap=0.5, prior=None):
    """`volume` (D, H, W); overlapping patches are averaged with a Hann weight, so no seams are visible. `prior`: volume on
    the same grid for networks with a second input."""
    size = volume.shape
    patch = [min(p, s) for p, s in zip(patch, size)]
    weight = _hann(patch)
    total, norm = 0, torch.zeros(size)
    peak = volume.abs().max()
    for corner in itertools.product(*(_starts(s, p, max(1, round(p * (1 - overlap)))) for s, p in zip(size, patch))):
        where = tuple(slice(c, c + p) for c, p in zip(corner, patch))
        batch = {"x0": volume[where][None, None].to(engine.device), "y": None, "meta": {"x0_max": peak[None]}}
        if prior is not None:
            batch["prior"] = prior[where][None, None].to(engine.device)
        piece = engine.reconstruct(batch)[0, 0].cpu() * weight
        total = torch.zeros(size, dtype=piece.dtype) if norm.sum() == 0 else total
        total[where] += piece
        norm[where] += weight
    return total / norm


def _ratio(step):
    """(p, q): p HR voxels are as long as q LR samples."""
    ratio = Fraction(step).limit_denominator(16)
    if abs(step - ratio) > 1e-4:
        raise ValueError(f"LR samples lie {step:.5g} HR voxels apart: patches need a simple ratio. Choose an HR spacing that "
                         "divides the slice increment, or a multiple of it, evenly")
    return ratio.numerator, ratio.denominator


@torch.inference_mode()
def super_resolve(engine, volume, patch=None, overlap=0.5):
    """`volume` as a scanner gave it (thick slices, HU) -> a Volume on the finer grid of the engine's `sr-ct` or
    `sr-ct-fourier` operator, over the same field of view, with the new affine and spacing.

    Every low-resolution patch goes through the operator's own `encode` and `init`, so it works for image networks and for
    those that need the physics. `patch` is the HR size (default: that of the training), rounded so that the two grids meet at
    the borders of the patches; overlapping patches are averaged with a Hann weight.

    The ratio of the voxel sizes is that of the operator. The slice increment must be the one of the training; the in-plane
    voxel size may differ from patient to patient, and the operator is then rebuilt, its lengths being in mm.
    """
    config = engine.hparams.physics or {}
    if config.get("type") not in ("sr-ct", "sr-ct-fourier") or len(config["img_size"]) != 3:
        raise ValueError(f"super_resolve needs an engine with a 3D sr-ct or sr-ct-fourier operator, not {config or 'none'}")
    from patternenhancer.Engineering.physics import build_physics

    steps = [step for step, _ in build_physics({**{k: v for k, v in config.items() if k != "pad"}, "type": "sr-ct"}).geometry]
    ratios = [_ratio(step) for step in steps]
    trained = np.broadcast_to(config["spacing"], 3)
    spacing = [float(s) / step for s, step in zip(volume.spacing, steps)]
    across = config.get("slice_axis", -3)
    if abs(spacing[across] / trained[across] - 1) > 0.05:
        raise ValueError(f"the slices are {volume.spacing[across]:.4g} mm apart; this model is for "
                         f"{trained[across] * steps[across]:.4g} mm")
    if any(abs(s / t - 1) > 0.25 for s, t in zip(spacing, trained)):
        warnings.warn(f"voxels of {spacing} mm, but the model was trained for {list(trained)} mm", stacklevel=2)

    # networks with up to three poolings want multiples of 8
    blocks = [math.lcm(p, 8) for p, _ in ratios]
    size = [max(1, round(n / b)) * b for n, b in zip(patch or config["img_size"], blocks)]
    lr_size = [n * q // p for n, (p, q) in zip(size, ratios)]
    operator_spacing = [float(t) if a == across else s for a, s, t in zip(range(-3, 0), spacing, trained)]  # keeps the ratio
    physics = build_physics({**config, "img_size": size, "spacing": operator_spacing}).to(engine.device)

    starts, padding = [], []
    for have, n, (_, q) in zip(volume.data.shape, lr_size, ratios):
        last = math.ceil(max(0, have - n) / q) * q
        stride = max(1, round(n * (1 - overlap) / q)) * q
        starts.append([*range(0, last, stride), last])
        padding = [0, last + n - have, *padding]
    lr = torch.nn.functional.pad(volume.data[None, None].float(), padding, mode="replicate")[0, 0]
    total = torch.zeros([n * p // q for n, (p, q) in zip(lr.shape, ratios)])
    norm, weight = torch.zeros_like(total), _hann(size)
    own, engine.simulator.physics = engine.physics, physics
    try:
        for corner in itertools.product(*starts):
            piece = lr[tuple(slice(c, c + n) for c, n in zip(corner, lr_size))]
            where = tuple(slice(c * p // q, c * p // q + n) for c, (p, q), n in zip(corner, ratios, size))
            total[where] += engine.reconstruct({"lr": piece[None, None].to(engine.device)})[0, 0].cpu() * weight
            norm[where] += weight
    finally:
        engine.simulator.physics = own
    extent = tuple(slice(math.ceil(n * p / q)) for n, (p, q) in zip(volume.data.shape, ratios))
    affine = np.array(volume.affine, float)
    for column, step in zip((0, 1, 2), (steps[1], steps[2], steps[0])):  # of the rows, columns and slices: the file's order
        affine[:3, column] /= step
        affine[:3, 3] -= affine[:3, column] * (step - 1) / 2  # the first HR voxel begins where the first LR voxel does
    return replace(volume, data=(total / norm)[extent], affine=affine, spacing=tuple(spacing), meta=dict(volume.meta))


def reconstruct_dynamic(engine, series, static, patch, overlap=0.5):
    """(T, D, H, W), one time point after the other: the prior of each is the result of the one before, and that of the first
    is the `static` scan (DDoS-UNet). Networks without a prior take the time points by themselves."""
    if engine.hparams.arch != "ddos-unet":
        return torch.stack([reconstruct_patches(engine, volume, patch, overlap) for volume in series])
    if static is None or static.shape != series.shape[1:]:
        raise ValueError("this network needs a static scan as first prior, on the grid of the series"
                         + (f": {tuple(static.shape)} is not {tuple(series.shape[1:])}" if static is not None else ""))
    out, prior = [], static * (series[0].abs().max() / static.abs().max())  # the two scans have unrelated scales
    for volume in series:
        prior = reconstruct_patches(engine, volume, patch, overlap, prior)
        out.append(prior)
    return torch.stack(out)


def _parameter(name, value, size, stacked):
    """A sampling parameter as a file stores it -> batched for the operator."""
    value = value.float() if not value.is_complex() else value
    if name == "om" and value.shape[-1] == 2:
        value = value.mT
    if name == "mask" and value.ndim == 1:
        value = value.expand(size)
    if not stacked:
        value = value[None, None] if name == "mask" and value.ndim == 2 else value[None]
    return value


def _operator_parameters(physics, y, params):
    """`params` (batched) with what the file lacks: a mask where k-space is not 0, and ESPIRiT coil maps from its centre."""
    if "mask" in physics.batch_params and "mask" not in params:  # not that of the operator, nor of the file before
        params["mask"] = (y != 0).any(1, keepdim=True).float()
    if "coil_maps" in physics.batch_params and "coil_maps" not in params:
        if y.shape[1] == 1:
            size = y.shape[2:] if "mask" in physics.batch_params else physics.img_size  # k-space may be larger than the image
            params["coil_maps"] = torch.ones(1, 1, *size, dtype=torch.cfloat, device=y.device)
        elif "mask" not in physics.batch_params:
            raise ValueError("non-Cartesian data of several coils need `coil_maps` in the file: ESPIRiT works on a Cartesian grid")
        else:
            from patternenhancer.Engineering.datasets.fastmri import coil_maps

            params["coil_maps"] = coil_maps(y)
    return params


@torch.inference_mode()
def reconstruct_measurements(engine, volume, batch_size=4):
    """Slices (S, H, W) or a volume (D, H, W) from the raw data in `volume.extra` (k-space or sinograms), through the engine's
    operator. 2D data have the slices first, a 3D sample is (channels or coils, ...).

    shortcut: ESPIRiT on a 3D volume holds coils^2 complex numbers per voxel in memory."""
    physics, y, device = engine.physics, volume.extra["y"], engine.device
    stored = {k: v for k, v in volume.extra.items() if k in physics.batch_params}
    if len(getattr(physics, "img_size", None) or ()) == 3:  # one 3D sample
        params = {k: (v.expand(1, *y.shape[-3:]) if k == "mask" else v)[None].to(device) for k, v in stored.items()}
        y = y[None].to(device)
        return engine.reconstruct({"y": y, "params": _operator_parameters(physics, y, params)})[0, 0].cpu()
    stacked = bool(volume.meta.get("slices_first"))
    stored = {k: _parameter(k, v, y.shape[-2:], stacked) for k, v in stored.items()}
    batches = []
    for start in range(0, len(y), batch_size):
        part = slice(start, start + batch_size)
        params = {k: (v[part] if stacked else v).to(device) for k, v in stored.items()}
        batches.append({"y": y[part], "params": {k: v.cpu() for k, v in _operator_parameters(physics, y[part].to(device), params).items()}})

    def on_device(batch):
        return {**batch, "y": batch["y"].to(device), "params": {k: v.to(device) for k, v in batch["params"].items()}}

    if engine.norm.mode == "legacy":  # these networks know an input relative to the maximum of its volume, not of the slice
        peak = torch.stack([engine.measure(on_device(b))["x0"].abs().max() for b in batches]).max()
        for b in batches:
            b["meta"] = {"x0_max": peak.expand(len(b["y"]))}  # the output is still scaled slice by slice, from the measurements
    return torch.cat([engine.reconstruct(on_device(b))[:, 0].cpu() for b in batches])


def resize_volume(volume, size, mode="trilinear"):
    """Interpolate to (D, H, W) over the same field of view, for networks that refine an interpolated image."""
    from patternenhancer.Engineering.physics.fft import resize

    steps = [new / old for new, old in zip(size, volume.data.shape[-3:])]
    affine = np.array(volume.affine, float)
    for column, step in zip((0, 1, 2), (steps[1], steps[2], steps[0])):
        affine[:3, column] /= step
        affine[:3, 3] -= affine[:3, column] * (step - 1) / 2
    data = volume.data if volume.data.ndim == 4 else volume.data[None]
    data = resize(data[:, None], size, mode)[:, 0]
    return replace(volume, data=data if volume.data.ndim == 4 else data[0], affine=affine,
                   spacing=tuple(s / step for s, step in zip(volume.spacing, steps)))
