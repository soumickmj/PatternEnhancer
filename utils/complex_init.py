"""Weight initialisation of the dual-space and motion-correction models: `model.apply(init_weights)`.

Original: NCC1701 Engineering/utilities.py (CustomInitialiseWeights), Soumick Chatterjee.
Changes: complex batch normalisation keeps its own initialisation (identity); the original filled the whole 2x2 matrix
with ones, which is singular.
"""
from torch import nn
from torchcomplex.nn.init import trabelsi_standard_


def init_weights(m):
    """Trabelsi (Glorot) for complex convolutions, N(0, 0.02) for real ones, N(1, 0.02) for real batch normalisation."""
    if "Conv" in type(m).__name__:
        if isinstance(m.weight, nn.ParameterList) or m.weight.is_complex():
            trabelsi_standard_(m.weight, kind="glorot")  # draws from numpy's global generator
        else:
            nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.modules.batchnorm._BatchNorm):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)
