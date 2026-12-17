"""Training without ground truth, chosen with ReconEngine's `self_supervised` option.

Both hide a part of the measurements from the network and compare its output with them, so the noise cannot be learnt.
`splitter(engine, batch, seeds) -> loss`, for a batch with measurements; the seeds (one per sample) decide the split.
Auxiliary outputs of a network are not trained. Inference uses all measurements.
"""
import torch


class SSDU:
    """Self-supervision via data undersampling (Yaman et al., MRM 2020, 10.1002/mrm.28378): any operator with a `mask`.

    A random `fraction` of the sampled k-space points is kept for the loss, the sum of the relative L2 and L1 errors; the
    others are the input. The central `centre`^d points always go to the input. All coils of a sample share one split.
    """

    def __init__(self, fraction=0.4, centre=4):
        if not 0 < fraction < 1:
            raise ValueError(f"fraction={fraction} is not between 0 and 1")
        self.fraction, self.centre = fraction, centre

    def split(self, mask, seeds):
        """Masks (input, loss) of (B, 1, *spatial); they are disjoint and add up to `mask`."""
        draw = torch.stack([torch.rand(mask.shape[1:], generator=torch.Generator().manual_seed(int(s))) for s in seeds])
        centre = draw[(..., *(slice(n // 2 - self.centre // 2, n // 2 - self.centre // 2 + self.centre) for n in mask.shape[2:]))]
        centre.fill_(1)
        held = mask * (draw.to(mask.device) < self.fraction)
        return mask - held, held

    def __call__(self, engine, batch, seeds):
        physics, y = engine.physics, batch["y"]
        before = physics.mask
        kept, held = self.split(before.expand(len(y), 1, *y.shape[2:]), seeds)
        physics.update(mask=kept)
        out, _, inputs, state = engine({**batch, "y": y * kept, "x0": physics.init(y * kept),
                                        "params": {**batch.get("params", {}), "mask": kept}})
        image = engine.image(out, inputs, state)
        if not image.is_complex():
            raise ValueError("ssdu compares k-space, which needs the phase of the image: use representation 'channels' (two "
                             "output channels) or 'complex' with a network that returns a complex image")
        physics.update(mask=held)
        target = (y * held).flatten(1)
        error = physics.A(image).flatten(1) - target
        physics.update(mask=before)  # an operator without a pattern keeps its mask from batch to batch
        relative = [(error.abs() ** p).sum(1) / (target.abs() ** p).sum(1).clamp_min(1e-12) for p in (1, 2)]
        return (relative[0] + (relative[1] + 1e-12).sqrt()).mean()


class Noise2Inverse:
    """Noise2Inverse (Hendriksen et al., IEEE TCI 2020, 10.1109/TCI.2020.3019647): any operator with view `angles`.

    The views are dealt out to `splits` interleaved subsets. The input is reconstructed from all subsets but one, the
    target from the one left out. The loss is the mean squared error in the network's units: with another loss the noise
    of the target would no longer average out. The first sample's seed picks the subset for the whole batch.
    """

    def __init__(self, splits=2):
        if splits < 2:
            raise ValueError(f"splits={splits} is less than 2")
        self.splits = splits

    def __call__(self, engine, batch, seeds):
        physics, y = engine.physics, batch["y"]
        before = physics.angles
        axis = -2 if y.ndim == 5 else -1  # cone-beam (rows, angles, columns), otherwise (detectors, angles)
        views = torch.arange(before.shape[-1], device=y.device)
        if len(views) < self.splits:
            raise ValueError(f"{len(views)} views cannot be split into {self.splits} subsets")
        left_out = views % self.splits == int(seeds[0]) % self.splits

        def part(chosen):
            physics.update(angles=before[..., chosen])
            measured = y.index_select(axis, views[chosen])
            return measured, physics.init(measured)

        target = engine.represent(part(left_out)[1])
        measured, x0 = part(~left_out)
        params = {**batch.get("params", {}), "angles": physics.angles}
        out, _, _, (low, scale) = engine({**batch, "y": measured, "x0": x0, "params": params})
        physics.update(angles=before)
        return torch.nn.functional.mse_loss(out, (target - low) / scale)


SELF_SUPERVISED = {"ssdu": SSDU, "noise2inverse": Noise2Inverse}


def build_self_supervised(config, physics=None):
    """`config` is {"type": "ssdu", "noise2inverse" or "auto", **constructor arguments}. "auto": noise2inverse for an operator
    with view angles, ssdu for one with a mask."""
    config = dict(config)
    kind = config.pop("type")
    if kind == "auto":
        has = getattr(physics, "batch_params", ())
        kind = "noise2inverse" if "angles" in has else "ssdu" if "mask" in has else None
        if kind is None:
            raise ValueError("no self-supervised method fits this operator: it has neither view angles nor a mask")
    if kind not in SELF_SUPERVISED:
        raise KeyError(f"unknown self-supervised method {kind!r}; known: auto, {', '.join(SELF_SUPERVISED)}")
    return SELF_SUPERVISED[kind](**config)
