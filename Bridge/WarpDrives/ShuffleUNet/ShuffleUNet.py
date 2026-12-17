"""ShuffleUNet, 2D and 3D, real-valued.

Original: NCC1701 Bridge/WarpDrives/ShuffleUNet/{net,pixel_shuffle,pixel_unshuffle,icnr}.py, Copyright 2020 Soumick
Chatterjee & OvGU:ESF:MEMoRIAL (identical copies in DDoS, FTSuperResDynMRI and superres).
Changes: the 2D and 3D variants of the unshuffle block and of the double convolution are one class each, driven by `d`;
ICNR is not ported, because the original re-initialised every convolution with Kaiming normal right after building them,
which overwrote it; `sys.exit` became `ValueError`. Parameter names are unchanged, so original state dicts load.

Known defect, kept so that the weights stay valid: in 3D the original `_pixel_shuffle` is not the inverse of the 3D
unshuffle (it permutes the spatial axes of the cube, ordering them 2, 3, 1); in 2D it is. `_pixel_shuffle` below is the
original formula for any number of dimensions.
"""
import torch
from torch import nn

from patternenhancer.Bridge.Registry import Capability, register


def _pixel_shuffle(x, r):
    """(B, C*r^n, *S) -> (B, C, *S*r), the original index arithmetic for n spatial dimensions."""
    n = x.dim() - 2
    size = list(x.shape)
    channels, spatial = size[1] // r**n, size[2:]
    x = x.contiguous().view(size[0], channels, *([r] * n), *spatial)
    order = list(range(2, 2 + 2 * n))
    order = (order[1::2] + order[0::2])[::-1]
    return x.permute(0, 1, *order).contiguous().view(size[0], channels, *(s * r for s in spatial))


def _pixel_unshuffle(x, r):
    """(B, C, *S) -> (B, C*r^n, *S/r): each r-block of voxels goes into channels."""
    n = x.dim() - 2
    batch, channels, *spatial = x.shape
    x = x.contiguous().view(batch, channels, *(v for s in spatial for v in (s // r, r)))
    x = x.permute(0, 1, *range(3, 2 + 2 * n, 2), *range(2, 2 + 2 * n, 2)).contiguous()
    return x.view(batch, channels * r**n, *(s // r for s in spatial))


class _DoubleConv(nn.Module):
    def __init__(self, conv, in_channels, out_channels, k_size, stride, bias=True):
        super().__init__()
        self.conv_1 = conv(in_channels, out_channels, k_size, stride, k_size // 2, bias=bias)
        self.conv_2 = conv(out_channels, out_channels, k_size, stride, k_size // 2, bias=bias)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv_2(self.relu(self.conv_1(x))))


class _ConvDecomp(nn.Module):
    """Four parallel convolutions: the 'wavelet' decomposition."""

    def __init__(self, conv, in_channels, out_channels, k_size, stride, bias=True):
        super().__init__()
        for i in range(1, 5):
            self.add_module(f"conv{i}", conv(in_channels, out_channels, k_size, stride, k_size // 2, bias=bias))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return tuple(self.relu(getattr(self, f"conv{i}")(x)) for i in range(1, 5))


class _PixelShuffle(nn.Module):
    def __init__(self, conv, in_c, out_c, kernel, stride, bias=True):
        super().__init__()
        self.conv = conv(in_c, out_c, kernel, stride, kernel // 2, bias=bias)

    def forward(self, x):
        return _pixel_shuffle(self.conv(x), 2)


class _PixelUnshuffle(nn.Module):
    def __init__(self, conv, norm, d, in_c, out_c, kernel, stride, bias=True):
        super().__init__()
        self.conv = conv(in_c, out_c, kernel, stride, kernel // 2, bias=bias)
        self.down_conv = nn.Module()
        self.down_conv.conv = nn.Sequential(
            conv(out_c * 2**d, out_c, kernel, stride, kernel // 2, bias=bias), norm(out_c), nn.ReLU(inplace=True),
            conv(out_c, out_c, kernel, stride, kernel // 2, bias=bias), norm(out_c), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.down_conv.conv(_pixel_unshuffle(self.conv(x), 2))


@register("shuffleunet", Capability(task=("recon", "sr", "denoise"), dim=("2d", "3d"), memory="high"),
          paper="10.23919/EUSIPCO54536.2021.9615963")
class ShuffleUNet(nn.Module):
    """`d` is the number of spatial dimensions, 2 or 3. The defaults are the 106,957,377-parameter model of the papers."""

    def __init__(self, d=3, in_ch=1, num_features=64, n_levels=3, out_ch=1, kernel_size=3, stride=1):
        super().__init__()
        if d not in (2, 3):
            raise ValueError(f"d must be 2 or 3, got {d}")
        conv, norm = (nn.Conv3d, nn.BatchNorm3d) if d == 3 else (nn.Conv2d, nn.BatchNorm2d)
        self.n_levels = n_levels
        filters = [num_features * 2**i for i in range(n_levels + 1)]
        ps_fact = 2 ** (d - 1)  # the channels after the shuffle are in/2, whatever d is

        self.conv_inp = _DoubleConv(conv, in_ch, filters[0], kernel_size, stride)
        self.wave_down = nn.ModuleList(_ConvDecomp(conv, f, f, kernel_size, stride) for f in filters[:-1])
        self.pix_unshuff = nn.ModuleList(
            _PixelUnshuffle(conv, norm, d, f, f, kernel_size, stride) for f in filters[:-1])
        self.conv_enc = nn.ModuleList(_DoubleConv(conv, a, b, kernel_size, stride) for a, b in zip(filters, filters[1:]))

        up = filters[-2::-1]  # the filters of the expansion levels, deepest first
        self.pix_shuff = nn.ModuleList(
            _PixelShuffle(conv, 2 * f, 2 * f * ps_fact, kernel_size, stride) for f in up)
        self.wave_up = nn.ModuleList(_ConvDecomp(conv, f, f, kernel_size, stride) for f in up)
        self.convup = nn.ModuleList(_DoubleConv(conv, f * 5, f, kernel_size, stride) for f in up)
        self.out = conv(filters[0], out_ch, kernel_size=1, stride=1, padding=0, bias=True)

        for m in self.modules():
            if isinstance(m, conv):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        encs = [self.conv_inp(x)]
        waves = []
        for wave_down, unshuffle, enc in zip(self.wave_down, self.pix_unshuff, self.conv_enc):
            waves.append(wave_down(encs[-1]))
            encs.append(enc(unshuffle(waves[-1][-1])))

        dec = encs.pop()
        for shuffle, wave_up, convup in zip(self.pix_shuff, self.wave_up, self.convup):
            skips = waves.pop()
            summed = [a + b for a, b in zip(wave_up(shuffle(dec)), skips)]
            dec = convup(torch.cat([encs.pop(), *summed], dim=1))
        return self.out(dec)
