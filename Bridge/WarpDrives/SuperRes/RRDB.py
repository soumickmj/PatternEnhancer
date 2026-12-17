"""RRDB and MultiScale: residual dense blocks for 3D MRI super-resolution (Beyond Nyquist).

Original: superres training/models/{RRDB,MultiScaleExperiment}.py (github.com/venkatesh-thiru/SuperRes), Copyright 2024
Venkatesh Thiru, Shudarsan Saravanan and co-authors. Changes: the `RDB` of both files is one class (`residual` adds the
input, as MultiScale's does); `featureFusion=False`, which crashed in the original (the RDBs were built without their
`outChannels`), builds three chained RDBs; `target_features` of MultiScale follows `nInitFeat` (the original fixed 6, the
only value that worked). Parameter names are unchanged, so original state dicts load.
"""
import torch
import torch.nn.functional as F
from torch import nn

from patternenhancer.Bridge.Registry import Capability, register


class make_dense(nn.Module):
    def __init__(self, nChannels, GrowthRate, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv3d(nChannels, GrowthRate, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=True)

    def forward(self, x):
        return torch.cat([x, F.relu(self.conv(x))], dim=1)


class RDB(nn.Module):
    def __init__(self, inChannels, outChannels, nDenseLayer, GrowthRate, KernelSize=3, residual=False):
        super().__init__()
        self.residual = residual
        channels = inChannels
        modules = []
        for _ in range(nDenseLayer):
            modules.append(make_dense(channels, GrowthRate, kernel_size=KernelSize))
            channels += GrowthRate
        self.dense_layers = nn.Sequential(*modules)
        self.conv_1x1 = nn.Conv3d(channels, outChannels, kernel_size=1, padding=0, bias=False)

    def forward(self, x):
        out = self.conv_1x1(self.dense_layers(x))
        return out + x if self.residual else out


@register("rrdb", Capability(task=("sr", "recon", "denoise"), dim=("3d",), memory="medium"),
          paper="10.3390/jimaging10090207")
class RRDB(nn.Module):
    """Three dense blocks with feature fusion. The defaults (1, 6, 6, 12) have the 246,865 parameters of the paper."""

    def __init__(self, nChannels=1, nDenseLayers=6, nInitFeat=6, GrowthRate=12, featureFusion=True,
                 kernel_config=(3, 3, 3, 3)):
        super().__init__()
        self.featureFusion = featureFusion
        k = kernel_config
        self.C1 = nn.Conv3d(nChannels, nInitFeat, kernel_size=k[0], padding=(k[0] - 1) // 2, bias=True)
        scale = (1, 2, 3) if featureFusion else (1, 1, 1)
        for i in range(3):
            self.add_module(f"RDB{i + 1}", RDB(nInitFeat * scale[i], nInitFeat, nDenseLayers, GrowthRate, k[i + 1]))
        self.FF_1X1 = nn.Conv3d(nInitFeat * (4 if featureFusion else 1), 1, kernel_size=1, padding=0, bias=True)

    def forward(self, x):
        first = F.relu(self.C1(x))
        r1 = self.RDB1(first)
        if not self.featureFusion:
            return self.FF_1X1(self.RDB3(self.RDB2(r1)))
        r2 = self.RDB2(torch.cat([first, r1], dim=1))
        r3 = self.RDB3(torch.cat([first, r1, r2], dim=1))
        return self.FF_1X1(torch.cat([first, r1, r2, r3], dim=1))


@register("multiscale", Capability(task=("sr", "recon", "denoise"), dim=("3d",), memory="medium"),
          paper="10.3390/jimaging10090207")
class MultiScale(nn.Module):
    """Three parallel residual dense branches with kernels 7, 5 and 3. The first two keep the original's fixed growth
    rate of 6."""

    def __init__(self, nChannels=1, nDenseLayers=6, nInitFeat=6, GrowthRate=12, kernel_config=(7, 5, 3)):
        super().__init__()
        growth = (6, 6, GrowthRate)
        for i, k in enumerate(kernel_config):
            self.add_module(f"C{i + 1}", nn.Conv3d(nChannels, nInitFeat, kernel_size=k, padding=(k - 1) // 2, bias=True))
            self.add_module(f"RDB{i + 1}", RDB(nInitFeat, nInitFeat, nDenseLayers, growth[i], k, residual=True))
        self.FF_1X1 = nn.Conv3d(3 * nInitFeat, 1, kernel_size=1, padding=0, bias=False)

    def forward(self, x):
        branches = [getattr(self, f"RDB{i}")(F.relu(getattr(self, f"C{i}")(x))) for i in (1, 2, 3)]
        return F.relu(self.FF_1X1(torch.cat(branches, dim=1)))
