"""Ground truth -> measurements, initial image and operator parameters. One code path for files and for training."""
import numpy as np
import torch

from patternenhancer.Engineering.physics import build_physics
from patternenhancer.Engineering.physics.identity import Identity
from patternenhancer.Engineering.physics.sr import SRKSpace

from .noise import add_noise
from .patterns import make_pattern
from .phase import synthetic_phase


class Simulator(torch.nn.Module):
    """Args:
        physics: the model's operator, or its config.
        pattern, noise: configs for patterns.py and noise.py.
        fine: CT and image-space operators simulate from a grid `fine` times finer than their own, which avoids the inverse
            crime. Fourier operators always simulate from `x` itself: `x` is band-limited, so its samples of k-space are
            exact, and a finer grid made from `x` either changes nothing (sinc) or only blurs (any other interpolation).
            `identity` has no grid at all.
        legacy: no noise and the model's own operator everywhere; only for reproducing published numbers.
        phase: config of `synthetic_phase` for magnitude images; the `x` returned is then complex.
        coils: {"coils": n, "radius": r} simulates new coil maps for each sample.
    """

    def __init__(self, physics, pattern=None, noise=None, fine=2.0, legacy=False, phase=None, coils=None):
        super().__init__()
        self.physics = physics if isinstance(physics, torch.nn.Module) else build_physics(physics)
        self.pattern, self.noise, self.phase, self.coils = pattern, noise, phase, coils
        self.fine, self.legacy = fine, legacy
        self.exact = self.physics.complex_image or isinstance(self.physics, (SRKSpace, Identity))

    def draw(self, shape, seeds, given=()):
        """The operator parameters of each sample, stacked. `given`: names of those that come with the batch."""
        if (self.pattern or {}).get("type") == "dynamic" and len(getattr(self.physics, "dims", ())) == len(shape):
            raise ValueError(f"{type(self.physics).__name__} would Fourier transform the time axis of images of {tuple(shape)}")
        drawn = []
        for seed in seeds:
            params = make_pattern(self.pattern, shape, seed) if self.pattern else {}
            if self.coils and "coil_maps" not in given:
                from patternenhancer.Engineering.physics.multicoil import simulate_coil_maps

                params["coil_maps"] = simulate_coil_maps(self.physics.img_size, seed=derive(seed, "coils"), **self.coils)
            drawn.append(params)
        return {k: torch.stack([d[k] for d in drawn]) for k in drawn[0]}

    def measure(self, x):
        """Noise-free measurements with the operator's present parameters."""
        if self.legacy or self.fine == 1 or self.exact:
            return self.physics.A(x)
        return self.physics.refine(self.fine).A(_upsample(x, self.fine))

    @torch.no_grad()
    def forward(self, x, seeds, given=None):
        """`x` is (B, C, *spatial); `seeds` has one non-negative integer per sample. `given`: operator parameters that belong
        to the data, for example measured coil maps; they replace the simulated ones."""
        if self.phase is not None:
            phase = [synthetic_phase(x.shape[2:], torch.Generator().manual_seed(derive(s, "phase")), **self.phase) for s in seeds]
            x = torch.polar(x.abs(), torch.stack(phase)[:, None].to(x)) if not x.is_complex() else x
        given = given or {}
        params = {k: v.to(x.device) for k, v in {**self.draw(x.shape[2:], seeds, given), **given}.items()}
        self.physics.update(**params)
        y = self.measure(x)
        if self.noise and not self.legacy:
            mask = getattr(self.physics, "mask", None)
            mask = [None] * len(x) if mask is None else mask.expand(len(x), *mask.shape[1:]).split(1)
            # the noise of a scanner image, where the operator measures the Fourier transform of that image
            encoded = self.noise["type"] == "ct-image" and hasattr(self.physics, "lr_image_size")
            clean = x.new_zeros(*x.shape[:2], *self.physics.lr_image_size) if encoded else y
            noisy = torch.cat([add_noise(clean[i:i + 1], self.noise, mask[i],
                                         torch.Generator(y.device).manual_seed(derive(seed, "noise")), x[i])
                               for i, seed in enumerate(seeds)])
            y = y + self.physics.encode(noisy) if encoded else noisy
        return {"x": x, "y": y, "x0": self.physics.init(y), "params": params}


def derive(seed, stream):
    """An independent seed for each use of a sample's seed."""
    return int(np.random.SeedSequence([int(seed), *stream.encode()]).generate_state(1)[0])


def _upsample(x, factor):
    """A smooth image on a finer grid whose pixels subdivide those of `x` and average to them exactly: without the
    correction the interpolation blurs, and the network would learn to sharpen that blur."""
    if x.is_complex():
        return torch.complex(_upsample(x.real, factor), _upsample(x.imag, factor))
    interpolate = torch.nn.functional.interpolate
    fine = interpolate(x, scale_factor=factor, mode="trilinear" if x.ndim == 5 else "bicubic")
    error = x - interpolate(fine, size=x.shape[2:], mode="area")
    return fine + interpolate(error, size=fine.shape[2:], mode="nearest")
