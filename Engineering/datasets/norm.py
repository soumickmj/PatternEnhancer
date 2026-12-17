"""Intensity normalisation around the network."""
import torch


def _peak(x):
    return x.abs().amax(dim=tuple(range(1, x.ndim)), keepdim=True).clamp_min(1e-12)


class Normaliser:
    """`apply` gives the network's inputs, `target_space` brings its output to where the loss compares it with
    `batch["x"]`, `undo` brings it to physical units.

    input   the inputs are divided by the peak of x0 and the output is multiplied back; the truth is never touched
    legacy  NCC1701 "divbymaxvol": x0 and x are each divided by their own volume maximum; for the published weights and models
            with a sigmoid
    window  (x - low) / (high - low) with a fixed `window`, for HU
    none    nothing

    Who divides in `legacy`: a dataset that scales a volume to its maximum says so with `meta["x_max"]`, the factor it took
    out, and then the normaliser must not divide again. The x0 of `pairs` is scaled like that too (`meta["x0_max"]`). An x0 that
    was simulated is in the units of x, whose volume maximum is 1; its own volume maximum is not known from one slice, and
    the ratio of the maxima of this x0 and this x stands in for it (on IXI mostly 0.75 to 1.5 times the true value, while the
    peak of the slice alone would make weak slices more than 10 times too bright). Without `x_max`, at inference, x0 is divided
    by `meta["x0_max"]`, or by its own peak.
    """

    modes = ("input", "legacy", "window", "none")

    def __init__(self, mode="input", window=None):
        if mode not in self.modes:
            raise ValueError(f"norm={mode!r} is not one of {self.modes}")
        if (mode == "window") != (window is not None):
            raise ValueError("norm='window' needs window=(low, high), and only it does")
        self.mode, self.window = mode, window

    def apply(self, batch, physics=None):
        """`physics` turns the offset of a window into that of `y`, for operators that do not keep constants."""
        batch = dict(batch)
        x0, low, scale = batch["x0"], 0.0, 1.0
        if self.mode == "window":
            low, high = self.window
            scale = high - low
        elif self.mode != "none":
            scale = _peak(x0)
            if self.mode == "legacy":
                scale = self._volume_max_x0(batch, scale)
        for key in ("x0", "y", "prior"):
            if key == "prior" and self.mode == "legacy" and "prior_max" in batch.get("meta", {}):
                continue  # the dataset has divided it by its own volume maximum
            if batch.get(key) is not None:
                s = scale if not torch.is_tensor(scale) else scale.reshape(-1, *[1] * (batch[key].ndim - 1))
                offset = physics.A(torch.full_like(x0, low)) if low and key == "y" and physics is not None else low
                batch[key] = (batch[key] - offset) / s if low else batch[key] / s
        if batch.get("x") is not None:
            if self.mode == "window":
                batch["x"] = (batch["x"] - low) / scale
            elif self.mode == "legacy" and "x_max" not in batch.get("meta", {}):
                batch["x"] = batch["x"] / _peak(batch["x"])
        return batch, (low, scale)

    @staticmethod
    def _volume_max_x0(batch, peak):
        meta = batch.get("meta", {})
        if "x_max" not in meta:
            return peak if meta.get("x0_max") is None else torch.as_tensor(meta["x0_max"]).to(peak).reshape(peak.shape)
        if "x0_max" in meta:
            return torch.ones_like(peak)
        return peak if batch.get("x") is None else peak / _peak(batch["x"]).reshape(peak.shape)

    def target_space(self, out, state):
        return out * state[1] if self.mode == "input" else out

    def undo(self, out, state):
        low, scale = state
        return out * scale + low
