"""Operator base class. Engineering/physics is the only package that may import deepinv.physics."""
import torch
from deepinv.physics import LinearPhysics

from patternenhancer.utils.discover import import_all

OPERATORS = {}


def register_operator(name):
    def wrap(cls):
        OPERATORS[name] = cls
        return cls

    return wrap


def build_physics(config, device="cpu"):
    """`config` is {"type": <name>, **constructor arguments}."""
    from patternenhancer.Engineering import physics

    import_all(physics)
    config = dict(config)
    name = config.pop("type")
    if name not in OPERATORS:
        raise KeyError(f"unknown operator {name!r}; known: {', '.join(sorted(OPERATORS))}")
    return OPERATORS[name](**config).to(device)


class Operator(LinearPhysics):
    """y = A(x) + n on image batches (B, C, *spatial).

    Complex images and k-space are native torch.cfloat. Everything that changes per sample (mask, angles,
    coil maps) is a buffer named in `batch_params` and is set with `update(**params)`, batched on dim 0.
    """

    batch_params: tuple = ()
    complex_image = False

    def update(self, **params):
        unknown = params.keys() - set(self.batch_params)
        if unknown:
            raise KeyError(f"{type(self).__name__} has no per-sample parameter {sorted(unknown)}")
        for name, value in params.items():
            setattr(self, name, value.float() if value is not None and value.dtype == torch.bool else value)

    def init(self, y):
        """Cheap initial image x0: zero-filled, density-compensated adjoint, FBP/FDK or interpolation."""
        raise NotImplementedError

    def encode(self, image):
        """Measurements from a low-resolution image read from disk; only SR operators that measure something else differ."""
        return image

    def transform(self, x):
        """The forward step inside unrolled networks. Fourier operators return the full, unmasked transform here."""
        return self.A(x)

    def backproject(self, y):
        """The backward step inside unrolled networks: inverse FFT, Hann-filtered back-projection or FDK."""
        return self.A_adjoint(y)

    def refine(self, factor):
        """Same measurements from an image grid `factor` times finer: simulating with it avoids the inverse crime."""
        raise NotImplementedError(f"{type(self).__name__} cannot simulate on a finer grid; use fine=1")

    def relative_adjoint_error(self, x):
        """|<Ax, y> - <x, A*y>| / |<Ax, y>| for random y, with x only giving shape, dtype and device."""
        return float(self.adjointness_test(u=x, num_samples=2))

    def as_deepinv(self):
        """Equivalent DeepInverse physics on real tensors (complex -> 2 channels), for DeepInverse models."""
        return self if not self.complex_image else _TwoChannel(self)


def to_channels(x):
    """(B, C, ...) complex -> (B, 2C, ...) real."""
    return torch.cat([x.real, x.imag], 1)


def to_complex(x):
    return torch.complex(*x.chunk(2, 1))


class _TwoChannel(LinearPhysics):
    def __init__(self, op):
        super().__init__(noise_model=op.noise_model)
        self.op = op

    def A(self, x, **kwargs):
        return to_channels(self.op.A(to_complex(x), **kwargs))

    def A_adjoint(self, y, **kwargs):
        return to_channels(self.op.A_adjoint(to_complex(y), **kwargs))

    def A_dagger(self, y, **kwargs):
        return to_channels(self.op.A_dagger(to_complex(y), **kwargs))
