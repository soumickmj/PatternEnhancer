"""ThisNewNet: an in-plane U-Net and a slice-wise SRCNN3D upsampler, for anisotropic (thick-slice) data.

Original: DDoS models/ThisNewNet.py, Copyright 2020 Soumick Chatterjee, OvGU. Changes: the loss left the model; training
mode returns `(out, aux)` and `aux_loss` rebuilds the original sum from it. Parameter names are unchanged.
`scale_factor` is per axis, e.g. (2, 1, 1) for slices twice as thick as the target.
"""
import math

from torch import nn

from patternenhancer.Bridge.Registry import Capability, register

from .SRCNN import SRCNN3D
from .UNet import UNet


@register("thisnewnet", Capability(task=("sr",), dim=("3d",), memory="medium"), paper="10.1016/j.artmed.2021.102196")
class ThisNewNet(nn.Module):
    """With `sliceup_first` the slices are upsampled first and only the output is supervised. Otherwise the U-Net
    output is supervised on the target's slice grid when `loss_inplane`, and the SRCNN3D intermediate volume when
    `loss_slice_count` > 1."""

    def __init__(self, scale_factor, in_channels=1, n_classes=1, depth=3, batch_norm=False, up_mode="upsample",
                 dropout=0.0, num_features=64, sliceup_first=False, loss_slice_count=2, loss_inplane=True):
        super().__init__()
        self.in_plane_upsampler = UNet(in_channels, n_classes, depth, round(math.log(num_features, 2)), True,
                                       batch_norm, up_mode, bool(dropout))
        self.slice_upsampler = SRCNN3D(in_channels, scale_factor, num_features)
        self.sliceup_first = sliceup_first
        self.loss_slice_count = loss_slice_count
        self.loss_inplane = loss_inplane

    def forward(self, images):
        if self.sliceup_first:
            return self.in_plane_upsampler(self.slice_upsampler.both(images)[0])
        in_plane = self.in_plane_upsampler(images)
        out, aux = self.slice_upsampler.both(in_plane)
        return (out, (in_plane, aux)) if self.training else out

    def aux_loss(self, aux, target, loss_fn):
        in_plane, slice_aux = aux
        loss = 0
        if self.loss_inplane:
            loss = loss + loss_fn(in_plane, target[:, :, ::self.slice_upsampler.scale_factor[0]])
        if self.loss_slice_count > 1:
            loss = loss + loss_fn(slice_aux, target)
        return loss
