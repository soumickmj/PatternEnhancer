"""The 3D vessel-segmentation U-Net with deep supervision (UNetVSeg), also the backbone of the perceptual loss.

Original: DDoS models/unet3DvSeg_DeepSup.py (identical to models/unet3D_DeepSup.py and, with `n1` fixed to 64, to
NCC1701 Engineering/pLoss/VesselSeg_UNet3d_DeepSup.py), Copyright 2020 Kartik Prabhu, Mahantesh Pattadkal & Soumick
Chatterjee, OvGU. Changes: the original returned `[out, d3_out, d4_out]` always; here the forward returns `out`, and
`(out, [d3_out, d4_out])` in training mode, with `aux_loss`. The original scripts never implemented the deep-supervision
loss (`sys.exit("Not Implimented yet")`): the weights used here, finer scale 2/3 and coarser 1/3 after resizing to the
target, follow `unet-mss` and are new. Parameter names are unchanged, so original state dicts load.
"""
import torch
import torch.nn.functional as F
from torch import nn

from patternenhancer.Bridge.Registry import Capability, register


class conv_block(nn.Module):
    def __init__(self, in_channels, out_channels, k_size=3, stride=1, padding=1, bias=True):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, k_size, stride, padding, bias=bias),
            nn.BatchNorm3d(out_channels), nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, k_size, stride, padding, bias=bias),
            nn.BatchNorm3d(out_channels), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.conv(x)


class up_conv(nn.Module):
    def __init__(self, in_channels, out_channels, k_size=3, stride=1, padding=1, bias=True):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2), nn.Conv3d(in_channels, out_channels, k_size, stride, padding, bias=bias),
            nn.BatchNorm3d(out_channels), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.up(x)


@register("unet-vseg", Capability(task=("recon", "sr", "denoise"), dim=("3d",), memory="high"),
          paper="10.1016/j.artmed.2021.102196")
class UNetVSeg(nn.Module):
    """Five levels, `n1` first-level filters, max pooling, nearest upsampling, batch norm. Sizes divisible by 16."""

    def __init__(self, in_ch=1, out_ch=1, n1=64):
        super().__init__()
        filters = [n1 * 2**i for i in range(5)]
        for i in range(1, 5):
            setattr(self, f"Maxpool{i}", nn.MaxPool3d(kernel_size=2, stride=2))
        self.Conv1 = conv_block(in_ch, filters[0])
        for i in range(1, 5):
            setattr(self, f"Conv{i + 1}", conv_block(filters[i - 1], filters[i]))
        self.Conv_d3 = conv_block(filters[1], 1)
        self.Conv_d4 = conv_block(filters[2], 1)
        for i in range(5, 1, -1):
            setattr(self, f"Up{i}", up_conv(filters[i - 1], filters[i - 2]))
            setattr(self, f"Up_conv{i}", conv_block(filters[i - 1], filters[i - 2]))
        self.Conv = nn.Conv3d(filters[0], out_ch, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        e1 = self.Conv1(x)
        e2 = self.Conv2(self.Maxpool1(e1))
        e3 = self.Conv3(self.Maxpool2(e2))
        e4 = self.Conv4(self.Maxpool3(e3))
        e5 = self.Conv5(self.Maxpool4(e4))

        d5 = self.Up_conv5(torch.cat((e4, self.Up5(e5)), dim=1))
        d4 = self.Up_conv4(torch.cat((e3, self.Up4(d5)), dim=1))
        d3 = self.Up_conv3(torch.cat((e2, self.Up3(d4)), dim=1))
        d2 = self.Up_conv2(torch.cat((e1, self.Up2(d3)), dim=1))
        out = self.Conv(d2)
        return (out, [self.Conv_d3(d3), self.Conv_d4(d4)]) if self.training else out

    def aux_loss(self, aux, target, loss_fn):
        return sum(c * loss_fn(F.interpolate(a, size=target.shape[2:], mode="trilinear"), target)
                   for c, a in zip((2 / 3, 1 / 3), aux))
