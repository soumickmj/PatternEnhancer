"""The U-Net inside the primal blocks of PD-UNet: 2D and 3D, real and complex.

Original: pd-unet models/unet.py (branches ct and mri), MIT, Copyright (c) 2022 phernst; pd-unet-conebeam
models/unet.py; NCC1701 Bridge/WarpDrives/PDUNet/{unet,cunet}.py, Copyright Soumick Chatterjee. All adapted from
https://discuss.pytorch.org/t/unet-implementation/426.
Changes: one class for the four copies; only the configuration that was ever used (depth 4, 32 features, batch
normalisation, linear upsampling). Parameter names are unchanged, so original state dicts load.
"""
import torch
import torch.nn.functional as F
import torchcomplex.nn as cnn
from torch import nn

WIDTHS = (32, 64, 128, 256)


class _ConvBlock(nn.Module):
    def __init__(self, lib, dim, inp, out):
        super().__init__()
        conv, norm = getattr(lib, f"Conv{dim}d"), getattr(lib, f"BatchNorm{dim}d")
        act = cnn.CReLU if lib is cnn else nn.ReLU if dim == 2 else nn.LeakyReLU
        self.block = nn.Sequential(conv(inp, out, 3, padding=1), act(), norm(out),
                                   conv(out, out, 3, padding=1), act(), norm(out))

    def forward(self, x):
        return self.block(x)


class _UpBlock(nn.Module):
    def __init__(self, lib, dim, inp, out):
        super().__init__()
        mode = "bilinear" if dim == 2 else "trilinear"
        self.up = nn.Sequential(lib.Upsample(scale_factor=2, mode=mode, align_corners=False),
                                getattr(lib, f"Conv{dim}d")(inp, out, 1))
        self.conv_block = _ConvBlock(lib, dim, inp, out)

    def forward(self, x, skip):
        return self.conv_block(torch.cat([_pad_to(self.up(x), skip.shape[2:]), skip], 1))


def _pad_to(x, size):
    """Sizes that are not divisible by 8 lose a row in the pooling. The 2D original wraps the width around."""
    pad = []
    for have, want in zip(reversed(x.shape[2:]), reversed(size)):
        pad += [(want - have) // 2, want - have - (want - have) // 2]
    if x.ndim == 4:
        x = F.pad(x, (*pad[:2], 0, 0), mode="circular")
        pad[:2] = 0, 0
    return F.pad(x, pad)


class UNet(nn.Module):
    """Every spatial size must be at least 8."""

    def __init__(self, dim, in_channels, out_channels, is_complex=False):
        super().__init__()
        lib = cnn if is_complex else nn
        self.down_path = nn.ModuleList(_ConvBlock(lib, dim, a, b) for a, b in zip((in_channels, *WIDTHS), WIDTHS))
        self.up_path = nn.ModuleList(_UpBlock(lib, dim, b, a) for a, b in reversed(list(zip(WIDTHS, WIDTHS[1:]))))
        self.last = getattr(lib, f"Conv{dim}d")(WIDTHS[0], out_channels, 1)
        self.pool = getattr(lib, f"AvgPool{dim}d")(2)

    def forward(self, x):
        skips = []
        for down in self.down_path[:-1]:
            skips.append(down(x))
            x = self.pool(skips[-1])
        x = self.down_path[-1](x)
        for up in self.up_path:
            x = up(x, skips.pop())
        return self.last(x)
