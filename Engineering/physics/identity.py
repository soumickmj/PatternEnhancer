"""Denoising: y = x + n."""
from .base import Operator, register_operator


@register_operator("identity")
class Identity(Operator):
    """No `refine`: with no operator there is no inverse crime, so simulate with `fine=1`."""

    def A(self, x, **kwargs):
        return x

    def A_adjoint(self, y, **kwargs):
        return y

    def A_dagger(self, y, **kwargs):
        return y

    def init(self, y):
        return y
