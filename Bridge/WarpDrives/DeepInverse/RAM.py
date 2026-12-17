"""The Reconstruct Anything Model (Terris et al. 2025, arXiv 2503.08915) on our `sr-ct` operator, zero-shot or fine-tuned.

The network is DeepInverse's, https://github.com/deepinv/deepinv, BSD-3-Clause, like its weights.
"""
import math

import torch
from deepinv.models import RAM

from patternenhancer.Bridge.Registry import Capability, register
from patternenhancer.Engineering.physics.base import Operator
from patternenhancer.Engineering.physics.sr import SRCT

from ._common import Loaded, pretrained_state, stack, unstack


class _UnitNorm(Operator):
    """`op` divided by its largest singular value, as RAM wants it. `op` is separable: the product of those of its axes."""

    def __init__(self, op):
        super().__init__()
        self.op, self.img_size = op, (1, *op.img_size)
        matrices = [getattr(op, f"forward{i}") for i in range(len(op.img_size))]
        self.scale = math.prod(float(torch.linalg.matrix_norm(w, 2)) for w in matrices if w is not None)

    def A(self, x, **kwargs):
        return self.op.A(x) / self.scale

    def A_adjoint(self, y, **kwargs):
        return self.op.A_adjoint(y) / self.scale


@register("ram", Capability(task=("sr",), dim=("2d", "3d"), sampling=("image",), needs_physics=True, memory="high"),
          paper="arXiv 2503.08915")
class ReconstructAnything(Loaded):
    """RAM is 2D. A volume is solved as coronal and as sagittal slices, which both hold the through-plane direction, and the
    two are averaged.

    pretrained: file with the weights, or True to download them; None only for a weight folder that is loaded afterwards.
    noise_hu, window_hu: noise of the low-resolution image, and the width of the HU window of the recipe.
    shortcut: the in-plane axis across the slices is only interpolated, so in-plane blur is removed in one of the two
    directions by each half of the average; train a 3D model if in-plane sharpening matters.
    """

    def __init__(self, pretrained=None, noise_hu=20.0, window_hu=4095.0, batch_size=64):
        super().__init__()
        self.noise, self.batch_size = noise_hu / window_hu, batch_size
        self.net = RAM(pretrained=False)
        if pretrained:
            state = pretrained_state("ram", pretrained)  # the published file has gains that the network does not use
            self.net.load_state_dict({k: v for k, v in state.items() if ".PhysicsBlock.gain" not in k})
            self.loaded.fill_(True)

    def solve(self, y, op):
        op = _UnitNorm(op)
        return torch.cat([self.net(part / op.scale, op, sigma=self.noise / op.scale) for part in y.split(self.batch_size)])

    def forward(self, x0, y, physics):
        self.check()
        if not isinstance(physics, SRCT):
            raise ValueError("ram is wired to the sr-ct operator")
        if y.ndim == 4:
            return self.solve(y, physics)
        config = physics._config
        if config.get("slice_axis", -3) != -3:
            raise ValueError("ram needs the slices along the first axis (slice_axis=-3)")
        spacing = torch.tensor(config["spacing"]).expand(3).tolist()
        factor = torch.tensor(config.get("factor", 1.0)).expand(2).tolist()
        out = []
        for across, along in ((-2, -1), (-1, -2)):
            w = getattr(physics, f"interp{across + 3}")
            image = y if w is None else torch.tensordot(y, w.to(y.dtype), ([across], [1])).movedim(-1, across)
            op = SRCT(**{**config, "img_size": (physics.img_size[0], physics.img_size[along]), "slice_axis": -2,
                         "spacing": (spacing[0], spacing[along]), "factor": factor[along]}).to(y.device)
            out.append(stack(self.solve(unstack(image, across), op), across, len(y)))
        return sum(out) / 2
