"""Motion correction of the centre of k-space.

Original: NCC1701 Bridge/WarpDrives/ReconResNet/CentreKSPMoCoNet.py, Copyright 2021 Soumick Chatterjee &
OvGU:ESF:MEMoRIAL. Changes: any image size (it was fixed to 256 x 256 with a 64 x 64 centre); images and k-space are
normalised per sample, the ground truth by its own maximum (`legacy_norm=True`: one maximum for the batch). The original
also divided the ground truth's k-space by the input's maximum, which cancels in the final normalisation, so it needs no
switch. Parameter names are unchanged, so original state dicts load.
"""
from torch import nn

from patternenhancer.Bridge.Registry import Capability, register
from patternenhancer.Engineering.physics.base import to_channels, to_complex
from patternenhancer.Engineering.physics.fft import centre_crop, centre_pad, fftc, ifftc
from patternenhancer.utils.complex_init import init_weights

from ..ReconResNet.KSPReconResNet import KSPResNet, peak
from ..ReconResNet.ReconResNet import ReconResNet


@register("centre-ksp-moco", Capability(modality=("mri",), task=("moco",), dim=("2d", "3d"), sampling=("cartesian",),
                                        domain=("kspace",), dtype=("real", "complex"), memory="medium"),
          model_ids={8: {}, 9: {"complex_moconet": True}})
class CentreKSPMoCoNet(nn.Module):
    """Image in, low-resolution magnitude image with maximum 1 out. The network is real (real and imaginary parts as
    channels) or complex (`complex_moconet`). `crop`: size of the k-space centre, an integer or (H, W); by default a
    quarter per axis, rounded up to what the down-sampling blocks can divide.

    Train the complex network with `out_act=None, do_batchnorm=True`. With the original defaults (model ID 9) its 56
    blocks without normalisation overflow torchcomplex's tanh, and the output is NaN from the first step.
    """

    def __init__(self, in_channels=1, out_channels=1, res_blocks=56, starting_nfeatures=64, updown_blocks=2,
                 is_relu_leaky=True, do_batchnorm=False, res_drop_prob=0.2, is_replicatepad=0, out_act="tanh",
                 forwardV=0, upinterp_algo="convtrans", post_interp_convtrans=False, is3D=False, complex_moconet=False,
                 inner_norm_ksp=True, crop=None, legacy_norm=False):
        super().__init__()
        self.complex_moconet, self.legacy_norm = complex_moconet, legacy_norm
        self.crop = (crop, crop) if isinstance(crop, int) else crop
        self.multiple = 2**updown_blocks
        shared = dict(res_blocks=res_blocks, starting_nfeatures=starting_nfeatures, updown_blocks=updown_blocks,
                      is_relu_leaky=is_relu_leaky, do_batchnorm=do_batchnorm, res_drop_prob=res_drop_prob,
                      out_act=out_act, forwardV=forwardV, upinterp_algo=upinterp_algo,
                      post_interp_convtrans=post_interp_convtrans, is3D=is3D)
        if complex_moconet:
            if in_channels != out_channels:
                raise ValueError("the complex network needs as many output as input channels")
            self.net = KSPResNet(in_channels, inner_norm_ksp=inner_norm_ksp, legacy_norm=legacy_norm, **shared)
        else:
            self.net = ReconResNet(2 * in_channels, 2 * out_channels, is_replicatepad=is_replicatepad, **shared)
        self.apply(init_weights)

    def _centre(self, x):
        size = self.crop or [-(-(n // 4) // self.multiple) * self.multiple for n in x.shape[-2:]]
        ksp = fftc(x)
        return centre_crop(ksp / peak(ksp, self.legacy_norm), size)

    def _image(self, ksp, size):
        image = ifftc(centre_pad(ksp, size)).abs()
        return image / peak(image, self.legacy_norm)

    def correct(self, x):
        size = x.shape[-2:]
        ksp = self._centre(x)
        out = self.net(ksp) if self.complex_moconet else to_complex(self.net(to_channels(ksp)).float())
        if out.shape[2:] != ksp.shape[2:]:
            raise ValueError(f"k-space centre {tuple(ksp.shape[2:])} must be divisible by {self.multiple} in each axis, "
                             "or use post_interp_convtrans=True")
        return self._image(out, size)

    def forward(self, x):
        out = self.correct(x)
        return (out, out) if self.training else out

    def aux_loss(self, aux, target, loss_fn):
        """Against the ground truth at the resolution the network can reach."""
        return loss_fn(aux, self._image(self._centre(target), target.shape[-2:]))
