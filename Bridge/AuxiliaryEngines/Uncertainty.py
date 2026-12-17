"""Pixel-wise uncertainty of a reconstruction from repeated, perturbed runs of an engine.

Methods (Chatterjee, Das et al., XAI.it 2023, for the first two): `mc-dropout` (dropout layers only are kept random),
`weight-noise` (Gaussian noise on the weights, a new draw for each run), `tta` (flips and turns of the input, undone on the
output; at most 8, or 4 for networks that remove sampling artefacts) and `ensemble` (the engine and the other weights in `members`).
"""
import torch
from torch.nn.modules.dropout import _DropoutNd

METHODS = ("mc-dropout", "weight-noise", "tta", "ensemble")


def _dihedral(x, k, flip):
    return torch.rot90(x.flip(-1) if flip else x, k, (-2, -1))


def _undo(x, k, flip):
    x = torch.rot90(x, -k, (-2, -1))
    return x.flip(-1) if flip else x


def _turns(engine, size, samples):
    """The flips and turns of `tta`. Undersampling artefacts have a direction: for a network trained on them only half turns
    and flips keep it."""
    quarter = size[-1] == size[-2] and engine.physics is None
    return [(k, f) for f in (False, True) for k in range(4) if quarter or k % 2 == 0][:samples]


@torch.no_grad()
def uncertainty(engine, batch, method, samples=8, seed=0, scale=0.01, members=()):
    """(mean, std) over `samples` runs of `engine.reconstruct(batch)`; the standard deviation is the unbiased one.

    scale: weight-noise only, standard deviation of the noise relative to that of each weight tensor.
    members: ensemble only, the other engines; `samples` is then the number of engines.
    Random choices are seeded and leave the global random generator as it was.
    """
    if method not in METHODS:
        raise ValueError(f"method {method!r} is not one of {METHODS}")
    net = engine.net
    if method == "ensemble":
        if not members:
            raise ValueError("ensemble needs other engines in `members`")
        engines = [engine, *members]
    elif samples < 2:
        raise ValueError("an uncertainty needs at least two samples")
    elif method == "mc-dropout" and not any(isinstance(m, _DropoutNd) and m.p > 0 for m in net.modules()):
        raise ValueError("mc-dropout: this network has no dropout layer (nn.Dropout*) with a probability above 0, so every run would "
                         "give the same image")
    elif method == "tta":
        if engine.needs_physics or batch.get("y") is not None:
            raise ValueError("tta turns images: it cannot be used with measurements, which would not turn with them")
        turns = _turns(engine, batch["x0"].shape, samples)
        samples = len(turns)

    outputs = []
    devices = [engine.device] if torch.device(engine.device).type == "cuda" else []
    state = {k: v.clone() for k, v in net.state_dict().items()} if method == "weight-noise" else None
    try:
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            generator = torch.Generator(engine.device).manual_seed(seed)
            if method == "mc-dropout":
                for m in net.modules():
                    if isinstance(m, _DropoutNd):
                        m.train()
            for i in range(len(engines) if method == "ensemble" else samples):
                if method == "ensemble":
                    outputs.append(engines[i].reconstruct(batch))
                elif method == "tta":
                    k, flip = turns[i]
                    moved = {**batch, **{key: _dihedral(batch[key], k, flip) for key in ("x0", "prior") if batch.get(key) is not None}}
                    outputs.append(_undo(engine.reconstruct(moved), k, flip))
                else:
                    if method == "weight-noise":
                        for p in net.parameters():
                            if p.is_floating_point() and p.numel() > 1:
                                p.add_(torch.randn(p.shape, generator=generator, device=p.device, dtype=p.dtype)
                                       * scale * p.std())
                    outputs.append(engine.reconstruct(batch))
                    if method == "weight-noise":
                        net.load_state_dict(state)  # each run perturbs the original weights, not the last draw
    finally:
        net.eval()
        if state is not None:
            net.load_state_dict(state)
    stack = torch.stack(outputs)
    mean = stack.mean(0)
    return mean, ((stack - mean).abs().square().sum(0) / (len(stack) - 1)).sqrt()


class Uncertain:
    """An engine for the functions of Inference.py (`reconstruct`, `device`, ...) that returns the mean of the runs.

    The standard deviations of those calls are kept: run the same inference call again after `replay()` and it returns
    them, in the same call order and without computing anything, in the same blending of patches as the mean:

        engine = Uncertain(engine, "mc-dropout", samples=8)
        mean = reconstruct_slices(engine, data)
        std = reconstruct_slices(engine.replay(), data)
    """

    def __init__(self, engine, method, samples=8, seed=0, **kwargs):
        self.engine, self.args, self.kwargs, self.stds, self.replaying = engine, (method, samples, seed), kwargs, [], None
        self.runs = samples  # really made: `tta` has fewer turns for some images

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def reconstruct(self, batch):
        if self.replaying is not None:
            return next(self.replaying)
        mean, std = uncertainty(self.engine, batch, *self.args, **self.kwargs)
        if self.args[0] == "tta":
            self.runs = len(_turns(self.engine, batch["x0"].shape, self.args[1]))
        self.stds.append(std)
        return mean

    def replay(self):
        self.replaying = iter(self.stds)
        return self
