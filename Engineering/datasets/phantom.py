"""Random ellipse phantoms: enough structure to test every pipeline without any data."""
import torch

from . import register_dataset


@register_dataset("phantom")
class Phantom(torch.utils.data.Dataset):
    """`window=(low, high)` maps the [0, 1] phantom to that range, for example HU."""

    def __init__(self, size, length=16, seed=0, n_ellipses=8, window=None):
        self.size, self.length, self.seed, self.n, self.window = tuple(size), length, seed, n_ellipses, window

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        if not 0 <= i < self.length:
            raise IndexError(i)
        g = torch.Generator().manual_seed(self.seed * 100003 + i)
        d = len(self.size)
        grid = torch.stack(torch.meshgrid(*(torch.linspace(-1, 1, n) for n in self.size), indexing="ij"))
        x = torch.where((grid / 0.85).square().sum(0) < 1, 0.4, 0.0)
        for _ in range(self.n):
            centre, radius = torch.rand(d, generator=g) - 0.5, 0.06 + 0.25 * torch.rand(d, generator=g)
            value = 0.6 * torch.rand(1, generator=g) - 0.2
            inside = ((grid - centre.view(-1, *[1] * d)) / radius.view(-1, *[1] * d)).square().sum(0) < 1
            x = torch.where(inside, x + value, x)
        x = x.clamp(0, 1)
        if self.window:
            x = self.window[0] + x * (self.window[1] - self.window[0])
        return {"x": x[None], "meta": {"subject": f"phantom{i}", "seed": i}}
