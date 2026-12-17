"""Measurement noise. The generator decides everything: same seed and device, same noise.

Magnitude images of noisy complex k-space are Rician by themselves; no separate model is needed.
"""
import torch

from patternenhancer.Engineering.physics.calibration import ct_image_noise


def noise_sigma(x, snr_db):
    """Standard deviation of the noise of every sample, whatever the operator: `snr_db` below the RMS of the ground-truth image x.

    With an orthonormal transform and full sampling this is also the noise per pixel of the image, for one coil and for coil maps with
    root-sum-of-squares 1. For complex data it counts both parts: a magnitude image has sigma / sqrt(2). For super-resolution it is
    the noise per voxel of the low-resolution image. Undersampling or another trajectory does not change it.

    In a radial image the density compensation makes the noise blue and scales it: measured per pixel at 256 x 256, 0.46 sigma for
    the fully sampled 512 spokes of 512 samples, 1.34 for 60 golden-angle spokes and 1.95 for 30.
    25 dB on IXI T1 is a signal-to-noise ratio of about 40 in the tissue of the fully sampled magnitude image.
    """
    return float(x.abs().square().mean().sqrt()) * 10 ** (-snr_db / 20)


def gaussian(y, mask, generator, sigma):
    """Complex (or real) white noise on the sampled entries. Recipes give `snr_db` instead of `sigma`, see `noise_sigma`."""
    noise = torch.randn(y.shape, dtype=y.dtype, device=y.device, generator=generator) * sigma
    return y + (noise if mask is None else noise * mask)


def ct(y, mask, generator, I0, sigma_e=0.0):
    """Transmission noise of line integrals: `I0` photons per ray, electronic noise of `sigma_e` counts."""
    from patternenhancer.Engineering.physics.ct import ct_noise

    return ct_noise(y, I0, sigma_e, generator)


NOISE = {"gaussian": gaussian, "ct": ct, "ct-image": ct_image_noise}


def add_noise(y, config, mask, generator, x=None):
    """`x` is the ground truth of `y`, for `snr_db`."""
    config = dict(config)
    name = config.pop("type")
    if name == "gaussian" and ("sigma" in config) == ("snr_db" in config):
        raise ValueError("give either sigma or snr_db")
    if "snr_db" in config:
        config["sigma"] = noise_sigma(x, config.pop("snr_db"))
    return NOISE[name](y, mask, generator, **config)
