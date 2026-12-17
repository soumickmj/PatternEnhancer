"""ReconResNet, 2D and 3D, real-valued.

Original: NCC1701 Bridge/WarpDrives/ReconResNet/ReconResNet.py, Copyright 2019 Soumick Chatterjee & OvGU:ESF:MEMoRIAL.
Changes: layer classes are passed instead of written to globals(); the six forward variants share one body; sinc
interpolation is in-house. Parameter names are unchanged, so original state dicts load.
"""
from types import SimpleNamespace

from torch import nn

from patternenhancer.Bridge.Registry import Capability, register
from patternenhancer.Engineering.physics.fft import resize


def _layers(is3D, batchnorm, replicate, leaky):
    d = "3d" if is3D else "2d"
    return SimpleNamespace(
        conv=getattr(nn, f"Conv{d}"), convtrans=getattr(nn, f"ConvTranspose{d}"), drop=getattr(nn, f"Dropout{d}"),
        norm=getattr(nn, f"{'Batch' if batchnorm else 'Instance'}Norm{d}"),
        pad=getattr(nn, f"{'Replication' if replicate else 'Reflection'}Pad{d}"),
        act=nn.PReLU if leaky else nn.ReLU, interp="trilinear" if is3D else "bilinear")


class ResidualBlock(nn.Module):
    def __init__(self, L, features, drop_prob):
        super().__init__()
        self.conv_block = nn.Sequential(
            L.pad(1), L.conv(features, features, 3), L.norm(features), L.act(), L.drop(p=drop_prob, inplace=True),
            L.pad(1), L.conv(features, features, 3), L.norm(features))

    def forward(self, x):
        return x + self.conv_block(x)


class DownsamplingBlock(nn.Module):
    def __init__(self, L, in_features, out_features):
        super().__init__()
        self.conv_block = nn.Sequential(
            L.conv(in_features, out_features, 3, stride=2, padding=1), L.norm(out_features), L.act())

    def forward(self, x):
        return self.conv_block(x)


class UpsamplingBlock(nn.Module):
    def __init__(self, L, in_features, out_features, mode, post_interp_convtrans):
        super().__init__()
        self.mode = mode
        self.interp = L.interp if mode == "convtrans" else mode
        self.post_interp_convtrans = post_interp_convtrans
        if post_interp_convtrans:
            self.post_conv = L.conv(out_features, out_features, 1)
        if mode == "convtrans":
            block = [L.convtrans(in_features, out_features, 3, stride=2, padding=1, output_padding=1)]
        else:
            block = [L.pad(1), L.conv(in_features, out_features, 3)]
        self.conv_block = nn.Sequential(*block, L.norm(out_features), L.act())

    def forward(self, x, out_shape):
        if self.mode != "convtrans":
            return self.conv_block(resize(x, out_shape, self.interp))
        x = self.conv_block(x)
        if self.post_interp_convtrans and x.shape[2:] != out_shape:
            x = self.post_conv(resize(x, out_shape, self.interp))
        return x


@register("reconresnet", Capability(task=("recon", "sr", "denoise", "moco"), dim=("2d", "3d"), memory="medium"),
          paper="10.1016/j.compbiomed.2022.105321", model_ids={0: {}})
class ReconResNet(nn.Module):
    """`forwardV` 0 is the paper; 1 to 5 add the input, then one more skip connection each (5: U-Net-like sums).

    With `upinterp_algo="convtrans"` and no `post_interp_convtrans`, image sizes must be divisible by
    2**updown_blocks. `out_act=None` gives a linear head, for HU.
    """

    def __init__(self, in_channels=1, out_channels=1, res_blocks=14, starting_nfeatures=64, updown_blocks=2,
                 is_relu_leaky=True, do_batchnorm=False, res_drop_prob=0.2, is_replicatepad=0, out_act="sigmoid",
                 forwardV=0, upinterp_algo="convtrans", post_interp_convtrans=False, is3D=False):
        super().__init__()
        L = _layers(is3D, do_batchnorm, is_replicatepad, is_relu_leaky)
        self.forwardV = forwardV
        nf = starting_nfeatures
        self.intialConv = nn.Sequential(L.pad(3), L.conv(in_channels, nf, 7), L.norm(nf), L.act())
        widths = [nf * 2**i for i in range(updown_blocks + 1)]
        self.downsam = nn.ModuleList(DownsamplingBlock(L, a, b) for a, b in zip(widths, widths[1:]))
        self.resblocks = nn.Sequential(*(ResidualBlock(L, widths[-1], res_drop_prob) for _ in range(res_blocks)))
        self.upsam = nn.ModuleList(UpsamplingBlock(L, b, a, upinterp_algo, post_interp_convtrans)
                                   for a, b in reversed(list(zip(widths, widths[1:]))))
        head = {"sigmoid": nn.Sigmoid, "relu": L.act, "tanh": nn.Tanh}.get(out_act)
        self.finalconv = nn.Sequential(L.pad(3), L.conv(nf, out_channels, 7), *([head()] if head else []))

    def forward(self, x):
        v = self.forwardV
        first = self.intialConv(x)
        if v >= 3:
            first = x + first
        downs = [first]
        for block in self.downsam:
            downs.append(block(downs[-1]))
        out = self.resblocks(downs[-1])
        if v >= 2:
            out = downs[-1] + out
        for block, skip in zip(self.upsam, reversed(downs[:-1])):
            out = block(out, skip.shape[2:])
            if v == 5:
                out = skip + out
        if v == 4:
            out = first + out
        out = self.finalconv(out)
        return x + out if v else out
