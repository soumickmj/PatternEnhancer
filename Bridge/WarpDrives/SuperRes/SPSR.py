"""SPSR_GG: structure-preserving super-resolution with a gradient branch, 3D (Beyond Nyquist).

Original: superres training/models/SPSR_GG.py (github.com/venkatesh-thiru/SuperRes), Copyright 2024 Venkatesh Thiru,
Shudarsan Saravanan and co-authors. Changes: training mode returns `(out, edge_out)` as before, and `aux_loss` compares
the gradient branch with the Sobel map of the target, which the original left out of its training script; the Sobel
kernel is shared with the `mixed-gradient` loss and `sobel_size` is honoured (the original ignored it, always using 3).
Parameter names are unchanged, so original state dicts load.
"""
import torch
import torch.nn.functional as F
from torch import nn

from patternenhancer.Bridge.Registry import Capability, register
from patternenhancer.Engineering.losses.gradient import sobel_edges

from .RRDB import RDB


@register("spsr", Capability(task=("sr", "recon", "denoise"), dim=("3d",), memory="high"),
          paper="10.3390/jimaging10090207")
class SPSR_GG(nn.Module):
    """Two RRDB branches, one on the image and one on its Sobel map. The defaults have the 493,754 parameters of the paper."""

    def __init__(self, nChannels=1, nDenseLayers=6, nInitFeat=6, GrowthRate=12, kernel_config=(3, 3, 3, 3), sobel_size=3):
        super().__init__()
        self.sobel_size = sobel_size
        k = kernel_config
        for suffix in ("", "_G"):  # the image branch, then the gradient branch
            self.add_module(f"C1{suffix}", nn.Conv3d(nChannels, nInitFeat, kernel_size=k[0], padding=(k[0] - 1) // 2, bias=True))
            for i in range(3):
                self.add_module(f"RDB{i + 1}{suffix}", RDB(nInitFeat * (i + 1), nInitFeat, nDenseLayers, GrowthRate, k[i + 1]))
        self.F1x1 = nn.Conv3d(nInitFeat * 8, 1, kernel_size=1, padding=0, bias=True)
        self.GF1x1 = nn.Conv3d(nInitFeat * 4, 1, kernel_size=1, padding=0, bias=True)

    def _branch(self, x, suffix):
        first = F.relu(getattr(self, f"C1{suffix}")(x))
        r1 = getattr(self, f"RDB1{suffix}")(first)
        r2 = getattr(self, f"RDB2{suffix}")(torch.cat([first, r1], dim=1))
        r3 = getattr(self, f"RDB3{suffix}")(torch.cat([first, r1, r2], dim=1))
        return first, r1, r2, r3

    def forward(self, x):
        image = self._branch(x, "")
        edges = self._branch(sobel_edges(x, self.sobel_size), "_G")
        out = F.relu(self.F1x1(torch.cat([t for pair in zip(image, edges) for t in pair], dim=1)))
        if not self.training:
            return out
        return out, F.relu(self.GF1x1(torch.cat(edges, dim=1)))

    def aux_loss(self, aux, target, loss_fn):
        return loss_fn(aux, sobel_edges(target, self.sobel_size))
