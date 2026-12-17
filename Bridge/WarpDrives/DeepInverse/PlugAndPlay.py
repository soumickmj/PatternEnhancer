"""DRUNet as a plug-and-play prior: super-resolution without training (DPIR, Zhang et al. 2021).

The network is DeepInverse's, https://github.com/deepinv/deepinv, BSD-3-Clause.
"""
import numpy as np
import torch
from deepinv.models import DRUNet

from patternenhancer.Bridge.Registry import Capability, register
from patternenhancer.Engineering.peft.adapt import inflate

from ._common import Loaded, pretrained_state, stack, unstack


@register("drunet-pnp", Capability(task=("sr",), dim=("2d", "3d"), sampling=("image",), needs_physics=True, memory="high"),
          paper="10.1109/TPAMI.2021.3088914")
class PlugAndPlay(Loaded):
    """Half-quadratic splitting: `iterations` times the proximal step of |A x - y|^2 (conjugate gradients on the operator of
    the recipe), then DRUNet as the denoiser, for noise that falls from `start_hu` to `noise_hu` in equal ratios.

    pretrained: file with the 2D weights, or True to download them; None only for a weight folder that is loaded afterwards.
    dim: 2 denoises every slice of the planes in `planes` (-3 axial, -2 coronal, -1 sagittal) and averages them. 3 is the 3D
        network started from the 2D weights. It has seen no 3D data: a start for fine-tuning rather than a denoiser.
    start_hu: the published 49/255 of the intensity range.
    window_hu: width of the HU window of the recipe, which the network sees as [0, 1].
    lam: weight of the prior, DPIR's lambda.
    """

    def __init__(self, pretrained=None, dim=2, planes=(-3, -2, -1), iterations=8, noise_hu=20.0, start_hu=800.0, lam=0.23,
                 window_hu=4095.0, batch_size=64):
        super().__init__()
        if dim not in (2, 3) or not 0 < noise_hu <= start_hu:
            raise ValueError("dim is 2 or 3, and 0 < noise_hu <= start_hu")
        self.dim, self.planes, self.batch_size, self.lam = dim, tuple(planes), batch_size, lam
        self.noise = noise_hu / window_hu
        self.sigmas = np.geomspace(start_hu, noise_hu, iterations) / window_hu
        with torch.device("meta"):  # its orthogonal initialisation takes minutes, for weights that are never used
            net = DRUNet(in_channels=1, out_channels=1, pretrained=None, dim=dim)
        self.net = net.to_empty(device="cpu")
        if pretrained:
            state = pretrained_state("drunet", pretrained)
            if dim == 3:
                # not DeepInverse's pretrained="download_2d": version 0.5.0 puts the 2D kernel into the last of three depth
                # positions, so that every layer moves the image by a slice, and it halves the upsampled features
                centre, mean = (inflate(state, self.net, how) for how in ("centre", "mean"))
                state = {k: centre[k] if centre[k].shape[-1] == 3 else mean[k] for k in state}
            self.net.load_state_dict(state)
            self.loaded.fill_(True)

    def denoise(self, x, sigma):
        if x.ndim == 5 and self.dim == 2:
            return torch.stack([stack(torch.cat([self.net(part, sigma) for part in unstack(x, axis).split(self.batch_size)]),
                                      axis, len(x)) for axis in self.planes]).mean(0)
        return self.net(x, sigma)

    def forward(self, x0, y, physics):
        self.check()
        if y.is_complex():
            raise ValueError("plug-and-play needs an operator that measures a low-resolution image, such as sr-ct")
        x = x0
        for sigma in map(float, self.sigmas):
            x = physics.prox_l2(x, y, gamma=sigma**2 / (self.lam * self.noise**2))
            x = self.denoise(x, sigma)
        return x
