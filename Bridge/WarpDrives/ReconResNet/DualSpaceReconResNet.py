"""ReconResNet in image space combined with its complex-valued k-space version.

Original: NCC1701 Bridge/WarpDrives/ReconResNet/DualSpaceReconResNet.py, Copyright 2021 Soumick Chatterjee &
OvGU:ESF:MEMoRIAL. Changes: output activations other than "sigmoid" work (the original crashed); k-space is normalised
per sample (`legacy_norm=True`: one maximum for the batch). Parameter names are unchanged, so original state dicts load.
"""
import torch
from torch import nn

from patternenhancer.Bridge.Registry import Capability, register
from patternenhancer.Engineering.physics.fft import fftc, ifftc
from patternenhancer.utils.complex_init import init_weights

from .KSPReconResNet import KSPResNet
from .ReconResNet import ReconResNet


@register("dualspace-resnet", Capability(modality=("mri",), task=("recon",), dim=("2d", "3d"), sampling=("cartesian",),
                                         domain=("dual",), memory="medium"), model_ids={2: {}})
class DualSpaceResNet(nn.Module):
    """Real image in, real image out. `connect_mode`: "serial" (k-space network, then image network), "parallel" (mean
    of both in k-space) or "w_parallel" (learned weight). The FFT is in-plane, also with `is3D`.

    `complex_norm` normalises the complex layers of the k-space network (see ComplexInstanceNorm). The original has none
    there ("none"): its output grows until the image network sees a constant and the gradient is NaN, within 18 to 58 steps
    for 3 seeds of 3. "rms" was the only stable choice that also learnt well (docs/complex-normalisation.md).
    """

    def __init__(self, in_channels=1, out_channels=1, res_blocks=14, starting_nfeatures=64, updown_blocks=2,
                 is_relu_leaky=True, do_batchnorm=False, res_drop_prob=0.2, is_replicatepad=0, out_act="sigmoid",
                 forwardV=0, upinterp_algo="convtrans", post_interp_convtrans=False, is3D=False,
                 connect_mode="w_parallel", inner_norm_ksp=True, legacy_norm=False, complex_norm="rms"):
        super().__init__()
        if connect_mode not in ("serial", "parallel", "w_parallel"):
            raise ValueError(f"connect_mode={connect_mode!r} is not serial, parallel or w_parallel")
        serial = connect_mode == "serial"
        if not serial and in_channels != out_channels:
            raise ValueError("the parallel modes need as many output as input channels")
        self.connect_mode = connect_mode
        shared = dict(res_blocks=res_blocks, starting_nfeatures=starting_nfeatures, do_batchnorm=do_batchnorm,
                      res_drop_prob=res_drop_prob, forwardV=forwardV, post_interp_convtrans=post_interp_convtrans,
                      is3D=is3D)
        self.imnet = ReconResNet(in_channels, out_channels, updown_blocks=updown_blocks, is_relu_leaky=is_relu_leaky,
                                 is_replicatepad=is_replicatepad, out_act=None if serial else "relu",
                                 upinterp_algo=upinterp_algo, **shared)
        self.kspnet = KSPResNet(in_channels, img_out_mode=2 if serial else 0, inner_norm_ksp=inner_norm_ksp,
                                legacy_norm=legacy_norm, complex_norm=complex_norm, **shared)
        if connect_mode == "w_parallel":
            self.parallel_kspweight = nn.Parameter(torch.full((1,), 0.5))
        self.finalact = {"sigmoid": nn.Sigmoid, "relu": nn.ReLU, "tanh": nn.Tanh}.get(out_act, nn.Identity)()
        self.apply(init_weights)

    def forward(self, x):
        restored = self.kspnet(fftc(x.float()))
        if self.connect_mode == "serial":
            return self.finalact(self.imnet(self.finalact(restored)))
        weight = self.parallel_kspweight if self.connect_mode == "w_parallel" else 0.5
        ksp = (1 - weight) * fftc(self.imnet(x).float()) + weight * restored  # float: no half-precision FFT
        return self.finalact(ifftc(ksp).abs())
