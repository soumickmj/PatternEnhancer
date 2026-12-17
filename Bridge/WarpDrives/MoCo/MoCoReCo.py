"""Motion correction of the k-space centre, then ReconResNet for the full resolution.

Original: NCC1701 Bridge/WarpDrives/ReconResNet/MoCoReCo.py, Copyright 2021 Soumick Chatterjee & OvGU:ESF:MEMoRIAL.
Changes: those of CentreKSPMoCoNet. Parameter names are unchanged, so original state dicts load.
"""
from torch import nn

from patternenhancer.Bridge.Registry import Capability, register
from patternenhancer.utils.complex_init import init_weights

from ..ReconResNet.ReconResNet import ReconResNet
from .CentreKSPMoCoNet import CentreKSPMoCoNet


@register("moco-reco", Capability(modality=("mri",), task=("moco",), dim=("2d", "3d"), sampling=("cartesian",),
                                  domain=("dual",), memory="high"), model_ids={10: {}})
class MoCoReCoNet(nn.Module):
    """Image in, image out. As in the original, the motion-correction part always has 56 residual blocks; `res_blocks`
    and `out_act` are those of the reconstruction part."""

    def __init__(self, in_channels=1, out_channels=1, res_blocks=14, starting_nfeatures=64, updown_blocks=2,
                 is_relu_leaky=True, do_batchnorm=False, res_drop_prob=0.2, is_replicatepad=0, out_act="sigmoid",
                 forwardV=0, upinterp_algo="convtrans", post_interp_convtrans=False, is3D=False, complex_moconet=False,
                 inner_norm_ksp=True, crop=None, legacy_norm=False):
        super().__init__()
        shared = dict(starting_nfeatures=starting_nfeatures, updown_blocks=updown_blocks, do_batchnorm=do_batchnorm,
                      res_drop_prob=res_drop_prob, is_replicatepad=is_replicatepad, forwardV=forwardV,
                      upinterp_algo=upinterp_algo, post_interp_convtrans=post_interp_convtrans, is3D=is3D)
        self.reconet = ReconResNet(in_channels, out_channels, res_blocks=res_blocks, is_relu_leaky=is_relu_leaky,
                                   out_act=out_act, **shared)
        self.moconet = CentreKSPMoCoNet(in_channels, out_channels, complex_moconet=complex_moconet,
                                        inner_norm_ksp=inner_norm_ksp, crop=crop, legacy_norm=legacy_norm, **shared)
        self.apply(init_weights)

    def forward(self, x):
        corrected = self.moconet.correct(x)
        out = self.reconet(corrected)
        return (out, corrected) if self.training else out

    def aux_loss(self, aux, target, loss_fn):
        return self.moconet.aux_loss(aux, target, loss_fn)
