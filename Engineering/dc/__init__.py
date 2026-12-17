"""Data consistency: put the measurements back into an image."""
import torch

from patternenhancer.Engineering.physics.nufft import Nufft


def hard(out, y, physics):
    """Keep the network's estimate only where nothing was measured. MRI operators only.

    Cartesian: F^-1 (y + (1 - M) F out). Radial, as in the ReconResNet paper: NUFFT of `out` on the fully sampled
    trajectory, measured spokes replaced, density-compensated adjoint.
    """
    if isinstance(physics, Nufft):
        full = physics.fully_sampled()
        measured, missing = full.transform(out).tensor_split([y.shape[-1]], -1)
        return full.backproject(torch.cat([y + (1 - getattr(physics, "mask", 1)) * measured, missing], -1))
    if not hasattr(physics, "mask"):
        raise TypeError(f"hard data consistency is not defined for {type(physics).__name__}; use soft")
    return physics.backproject(y + (1 - physics.mask) * physics.transform(out))


def soft(out, y, physics, gamma=1.0):
    """argmin_x gamma/2 |A x - y|^2 + 1/2 |x - out|^2, for any linear operator."""
    return physics.prox_l2(out, y, gamma)


MODES = {"hard": hard, "soft": soft}
