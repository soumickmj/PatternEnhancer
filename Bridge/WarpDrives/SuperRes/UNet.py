"""The fixed five-level 3D U-Net of the Beyond Nyquist repository (UNetModel.py).

Original: superres training/models/UNetModel.py (github.com/venkatesh-thiru/SuperRes), Copyright 2024 Venkatesh Thiru,
Shudarsan Saravanan and co-authors. Not the "UNet" of the paper's tables: that is `unet3d` (5.4 M parameters).
Changes: the encoder and decoder blocks are built in loops. The original shares one PReLU between all layers; so does
this, which the state dict shows as the same `weight` under every activation. Parameter names are unchanged.
"""
import torch
from torch import nn

from patternenhancer.Bridge.Registry import Capability, register


def _conv(in_channel, filters, activation):
    return nn.Sequential(nn.Conv3d(in_channel, filters, kernel_size=3, stride=1, padding=1), nn.BatchNorm3d(filters),
                         activation, nn.Conv3d(filters, filters, kernel_size=3, stride=1, padding=1),
                         nn.BatchNorm3d(filters))


def _convtrans(in_channel, filters, activation):
    return nn.Sequential(nn.ConvTranspose3d(in_channel, filters, kernel_size=3, stride=2, padding=1, output_padding=1),
                         nn.BatchNorm3d(filters), activation)


@register("beyondnyquist-unet", Capability(task=("sr", "recon", "denoise"), dim=("3d",), memory="high"),
          paper="10.3390/jimaging10090207")
class Unet(nn.Module):
    """Sizes divisible by 32. `filters` has no default in the original; 8 is the value of its notebook."""

    def __init__(self, in_channel=1, out_channel=1, filters=8):
        super().__init__()
        activation = nn.PReLU()
        f = filters
        widths = [in_channel, f, 2 * f, 4 * f, 8 * f, 16 * f]
        for i in range(5):
            self.add_module(f"encoder_{i + 1}", _conv(widths[i], widths[i + 1], activation))
            self.add_module(f"pool_{i + 1}", nn.MaxPool3d(kernel_size=2, stride=2, padding=0))
        self.latentSpace = _conv(16 * f, 32 * f, activation)
        up = [32 * f, 16 * f, 8 * f, 4 * f, 2 * f, f]
        for i in range(5):
            self.add_module(f"decoder_{i + 1}", _convtrans(up[i], up[i], activation))
            self.add_module(f"decoder_up_{i + 1}", _conv(up[i] + up[i + 1], up[i + 1], activation))
        self.out = _conv(f, out_channel, activation)

    def forward(self, x):
        skips = []
        for i in range(1, 6):
            skips.append(getattr(self, f"encoder_{i}")(x))
            x = getattr(self, f"pool_{i}")(skips[-1])
        x = self.latentSpace(x)
        for i in range(1, 6):
            x = getattr(self, f"decoder_up_{i}")(torch.cat([getattr(self, f"decoder_{i}")(x), skips.pop()], dim=1))
        return self.out(x)
