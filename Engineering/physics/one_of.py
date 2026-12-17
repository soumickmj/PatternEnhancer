"""Several operators behind one: cross-scale training, where every batch has another super-resolution factor."""
import torch

from .base import Operator, build_physics, register_operator


@register_operator("one-of")
class OneOf(Operator):
    """`operators` are configs. `which` (drawn by the pattern {"type": "which", "n": <how many>}) picks one for the whole
    batch, by its first sample: the measurements of different operators differ in size. Only for image networks."""

    batch_params = ("which",)

    def __init__(self, operators):
        super().__init__()
        self.operators = torch.nn.ModuleList(build_physics(o) for o in operators)
        self.which = None
        sizes = {tuple(o.img_size) for o in self.operators}
        if len(sizes) != 1:
            raise ValueError(f"the operators are for images of different sizes: {sorted(sizes)}")
        self.img_size = sizes.pop()

    @property
    def now(self):
        return self.operators[0 if self.which is None else int(self.which.flatten()[0])]

    def A(self, x, **kwargs):
        return self.now.A(x)

    def A_adjoint(self, y, **kwargs):
        return self.now.A_adjoint(y)

    def init(self, y):
        return self.now.init(y)

    def refine(self, factor):
        return self.now.refine(factor)
