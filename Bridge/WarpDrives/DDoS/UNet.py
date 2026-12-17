"""U-Net family of the dynamic and static super-resolution papers: UNet, DDoS-UNet, UNet with multi-scale supervision.

Original: DDoS models/{unet3D,unet3DMSS}.py (also in FTSuperResDynMRI and superres), Copyright 2020 Soumick Chatterjee &
Chompunuch Sarasaen, OvGU. Adapted from https://discuss.pytorch.org/t/unet-implementation/426.
Changes: 2D or 3D by `is3D` (3D is the original); the dead `center_crop` is gone; `assert` became `ValueError`;
UNetMSS returns `(out, aux)` in training mode and has `aux_loss`, instead of leaving the weighting to the training script.
Parameter names are unchanged, so original state dicts load (the HF weights FTSRDyn_UNet3D_* load strictly).
"""
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from patternenhancer.Bridge.Registry import Capability, register


def _layers(is3D):
    d = "3d" if is3D else "2d"
    return SimpleNamespace(conv=getattr(nn, f"Conv{d}"), convtrans=getattr(nn, f"ConvTranspose{d}"),
                           norm=getattr(nn, f"BatchNorm{d}"), drop=getattr(nn, f"Dropout{d}"),
                           pool=getattr(F, f"avg_pool{d}"), interp="trilinear" if is3D else "bilinear")


class UNetConvBlock(nn.Module):
    def __init__(self, L, in_size, out_size, padding, batch_norm):
        super().__init__()
        block = []
        for a in (in_size, out_size):
            block += [L.conv(a, out_size, kernel_size=3, padding=int(padding)), nn.ReLU()]
            if batch_norm:
                block.append(L.norm(out_size))
        self.block = nn.Sequential(*block)

    def forward(self, x):
        return self.block(x)


class UNetUpBlock(nn.Module):
    def __init__(self, L, in_size, out_size, up_mode, padding, batch_norm):
        super().__init__()
        self.interp = L.interp
        if up_mode == "upconv":
            self.up = L.convtrans(in_size, out_size, kernel_size=2, stride=2)
        else:
            self.up = nn.Sequential(nn.Upsample(mode=L.interp, scale_factor=2), L.conv(in_size, out_size, kernel_size=1))
        self.conv_block = UNetConvBlock(L, in_size, out_size, padding, batch_norm)

    def forward(self, x, bridge):
        up = F.interpolate(self.up(x), size=bridge.shape[2:], mode=self.interp)
        return self.conv_block(torch.cat([up, bridge], 1))


class _UNetBase(nn.Module):
    """The down path, the up path and the head, shared by the plain and the multi-scale U-Net."""

    def __init__(self, in_channels, n_classes, depth, wf, padding, batch_norm, up_mode, dropout, is3D):
        super().__init__()
        if up_mode not in ("upconv", "upsample"):
            raise ValueError(f"up_mode must be 'upconv' or 'upsample', got {up_mode!r}")
        L = self.L = _layers(is3D)
        self.padding = padding
        self.depth = depth
        self.dropout = L.drop() if dropout else nn.Sequential()
        prev_channels = in_channels
        self.down_path = nn.ModuleList()
        for i in range(depth):
            self.down_path.append(UNetConvBlock(L, prev_channels, 2 ** (wf + i), padding, batch_norm))
            prev_channels = 2 ** (wf + i)
        self.latent_channels = prev_channels
        self.up_path = nn.ModuleList()
        self.up_channels = []
        for i in reversed(range(depth - 1)):
            self.up_path.append(UNetUpBlock(L, prev_channels, 2 ** (wf + i), up_mode, padding, batch_norm))
            prev_channels = 2 ** (wf + i)
            self.up_channels.append(prev_channels)
        self.last = L.conv(prev_channels, n_classes, kernel_size=1)

    def down(self, x):
        blocks = []
        for i, block in enumerate(self.down_path):
            x = block(x)
            if i != len(self.down_path) - 1:
                blocks.append(x)
                x = self.L.pool(x, 2)
        return self.dropout(x), blocks


@register("unet3d", Capability(task=("recon", "sr", "denoise"), dim=("2d", "3d"), memory="medium"),
          paper="10.1016/j.artmed.2021.102196")
class UNet(_UNetBase):
    """U-Net (Ronneberger et al. 2015) with average pooling and a trilinear (bilinear) resize to the skip's size.

    `wf` is the log2 of the first layer's filters. `up_mode`: "upconv" is a transposed convolution, "upsample" a resize
    followed by a 1x1 convolution (DDoS-UNet). The name is historical: `is3D=False` gives the 2D network.
    """

    def __init__(self, in_channels=1, n_classes=1, depth=3, wf=6, padding=True, batch_norm=False, up_mode="upconv",
                 dropout=False, is3D=True):
        super().__init__(in_channels, n_classes, depth, wf, padding, batch_norm, up_mode, dropout, is3D)

    def forward(self, x):
        x, blocks = self.down(x)
        for i, up in enumerate(self.up_path):
            x = up(x, blocks[-i - 1])
        return self.last(x)


@register("ddos-unet", Capability(task=("sr",), dim=("3d", "3d+t"), memory="medium"), paper="10.1109/ACCESS.2024.3427674")
class DDoSUNet(UNet):
    """The dual-channel U-Net of DDoS. The engine gives `[x0, prior]`; the weights expect `[prior, current]`."""

    def __init__(self, in_channels=2, n_classes=1, up_mode="upsample", **kwargs):
        if in_channels != 2:
            raise ValueError("DDoS-UNet takes the current image and its prior: in_channels must be 2")
        super().__init__(in_channels, n_classes, up_mode=up_mode, **kwargs)

    def forward(self, x):
        return super().forward(x.flip(1))


@register("unet-mss", Capability(task=("recon", "sr", "denoise"), dim=("2d", "3d"), memory="medium"),
          paper="10.3390/jimaging10090207")
class UNetMSS(_UNetBase):
    """U-Net with multi-scale supervision: side outputs of the up path, resized to the output (default: nearest).

    In training mode the forward returns `(out, side_outputs)`; `aux_loss` weighs the side losses by `mss_coeff`,
    which sums to 1 and favours the finer scales (2:1 for two levels). `mss_level` side outputs are taken from the
    deepest levels, the latent one first when `mss_fromlatent`. With `mss_interpb4` the resize comes before the 1x1
    convolution (the original's evaluation setting): memory-hungry at full resolution. The defaults are the model of the
    Beyond Nyquist paper (5,418,563 parameters), except `mss_up`: the paper says nearest-neighbour, the original code
    defaulted to trilinear.
    """

    def __init__(self, in_channels=1, n_classes=1, depth=3, wf=6, padding=True, batch_norm=False, up_mode="upconv",
                 dropout=False, mss_level=2, mss_fromlatent=True, mss_up="nearest", mss_interpb4=False, is3D=True):
        super().__init__(in_channels, n_classes, depth, wf, padding, batch_norm, up_mode, dropout, is3D)
        n_up = len(self.up_path)
        self.mss_first = max(0, n_up - 1 - mss_level)  # the first up block that is supervised; the last one is the output
        mss_features = ([self.latent_channels] if mss_fromlatent else []) + self.up_channels[self.mss_first:n_up - 1]
        if len(mss_features) != mss_level:
            raise ValueError(f"mss_level={mss_level} with mss_fromlatent={mss_fromlatent} does not fit depth={depth}: "
                             f"it gives {len(mss_features)} side outputs")
        self.mss_level = mss_level
        self.mss_up = mss_up
        self.mss_fromlatent = mss_fromlatent
        self.mss_interpb4 = mss_interpb4
        self.mss_convs = nn.ModuleList(self.L.conv(f, n_classes, kernel_size=1) for f in mss_features)
        alphas = [2**i for i in range(mss_level - 1, -1, -1)]  # coarse scales count less
        self.mss_coeff = [0.5] if mss_level == 1 else [a / sum(alphas) for a in alphas][::-1]

    def forward(self, x):
        x, blocks = self.down(x)
        mss = [x] if self.mss_fromlatent else []
        for i, up in enumerate(self.up_path):
            x = up(x, blocks[-i - 1])
            if self.training and self.mss_first <= i < len(self.up_path) - 1:
                mss.append(x)
        out = self.last(x)
        if not self.training:
            return out
        size = out.shape[2:]
        if self.mss_interpb4:
            side = [conv(F.interpolate(m, size=size, mode=self.mss_up)) for conv, m in zip(self.mss_convs, mss)]
        else:
            side = [F.interpolate(conv(m), size=size, mode=self.mss_up) for conv, m in zip(self.mss_convs, mss)]
        return out, side

    def aux_loss(self, aux, target, loss_fn):
        return sum(c * loss_fn(a, target) for c, a in zip(self.mss_coeff, aux))
