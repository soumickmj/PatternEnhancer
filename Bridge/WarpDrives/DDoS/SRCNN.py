"""SRCNN3D, versions 1 to 3, as one class.

Original: DDoS models/{SRCNN3D,SRCNN3Dv2,SRCNN3Dv3}.py, Copyright 2020 Soumick Chatterjee & Geetha Doddapaneni Gopinath, OvGU.
Changes: `version` selects the original class; the layers carry the original names of that version (v1: `conv_6`,
v2: `conv_6s`, v3: `conv_6s` and `conv_6s_post`), so original state dicts load. Training mode returns `(out, aux)`
where `aux` is the intermediate volume the original also returned; `aux_loss` is its loss against the target (the
original summed the two losses with equal weight). Only `n_channels=1` works: the "shuffle" is a plain `view`.
"""
import math

from torch import nn

from patternenhancer.Bridge.Registry import Capability, register


def _block(in_c, out_c, kernel_size, stride=1):
    return nn.Sequential(nn.Conv3d(in_c, out_c, kernel_size, stride, padding=kernel_size // 2),
                         nn.BatchNorm3d(out_c), nn.ReLU(inplace=True))


@register("srcnn3d", Capability(task=("sr",), dim=("3d",), memory="low"), paper="10.1016/j.artmed.2021.102196")
class SRCNN3D(nn.Module):
    """`version` 1 reshapes one prod(scale_factor)-channel map; 2 and 3 upscale axis by axis (3 adds a convolution between)."""

    def __init__(self, n_channels=1, scale_factor=2, num_features=32, kernel_size=3, stride=1, version=1):
        super().__init__()
        if version not in (1, 2, 3):
            raise ValueError(f"version must be 1, 2 or 3, got {version}")
        self.version = version
        self.scale_factor = (scale_factor,) * 3 if isinstance(scale_factor, int) else tuple(scale_factor)
        self.n_channels = n_channels
        nf = num_features
        self.conv_1 = _block(n_channels, nf, kernel_size, stride)
        for i in range(2, 6):
            self.add_module(f"conv_{i}", _block(nf, nf, kernel_size, stride))
        if version == 1:
            self.conv_6 = _block(nf, math.prod(self.scale_factor), kernel_size, stride)
        else:
            self.conv_6s = nn.ModuleList()
            self.conv_6s_post = nn.ModuleList() if version == 3 else None
            in_features = nf
            for s_i, s in enumerate(self.scale_factor):
                if s > 1:
                    out_features = math.prod(self.scale_factor[s_i:])
                    self.conv_6s.append(_block(in_features if version == 2 else nf, out_features, kernel_size, stride))
                    if version == 2:
                        in_features = out_features // s
                    else:
                        self.conv_6s_post.append(_block(out_features // s, nf, kernel_size, stride))
        self.conv_7 = _block(n_channels, nf, kernel_size)
        self.conv_8 = _block(nf, nf, kernel_size)
        self.conv_9 = _block(nf, nf, kernel_size)
        self.conv_10 = nn.Sequential(nn.Conv3d(nf, n_channels, kernel_size, padding=kernel_size // 2), nn.Sigmoid())

    def _upscale(self, x):
        if self.version == 1:
            x = self.conv_6(x)
            return x.view(x.shape[0], self.n_channels, *(n * s for n, s in zip(x.shape[2:], self.scale_factor)))
        index = 0
        for axis, s in enumerate(self.scale_factor):
            if s > 1:
                x = self.conv_6s[index](x)
                size = list(x.shape)
                size[1] //= s
                size[2 + axis] *= s
                x = x.view(size)
                if self.version == 3 and axis + 1 < len(self.scale_factor):
                    x = self.conv_6s_post[index](x)
                index += 1
        return x

    def both(self, image):
        """(output, intermediate volume): what the original always returned."""
        out_1 = self.conv_1(image)
        out_3 = out_1 + self.conv_3(self.conv_2(out_1))
        out_5 = out_1 + self.conv_5(self.conv_4(out_3))
        up = self._upscale(out_5)
        out_7 = self.conv_7(up)
        out_9 = out_7 + self.conv_9(self.conv_8(out_7))
        return self.conv_10(out_9), up

    def forward(self, image):
        out, up = self.both(image)
        return (out, up) if self.training else out

    def aux_loss(self, aux, target, loss_fn):
        return loss_fn(aux, target)
