"""Interface to a diffusion prior: DiffPIR (Zhu et al., CVPR-W 2023) through DeepInverse's sampler.

Only the interface is here. There are no default weights and no claim about quality: the denoiser is DeepInverse's DRUNet,
which is a Gaussian denoiser and not a diffusion model trained on this task. The DiffPIR code is DeepInverse's,
https://github.com/deepinv/deepinv, BSD-3-Clause.
"""
import torch
from deepinv.models import DRUNet
from deepinv.optim.data_fidelity import L2
from deepinv.sampling import DiffPIR as Sampler

from patternenhancer.Bridge.Registry import Capability, register
from patternenhancer.Engineering.physics.base import to_channels

from ..DeepInverse._common import Loaded, pretrained_state


@register("diffusion-diffpir", Capability(task=("recon", "sr", "denoise"), dim=("2d",), domain=("image", "kspace", "sinogram"),
                                          needs_physics=True, memory="medium"), paper="10.1109/CVPRW59228.2023.00129")
class DiffPIR(Loaded):
    """A posterior sample: `iterations` steps of denoising, data-consistency proximal step and diffusion noise.

    pretrained: file with the weights of a DRUNet (1 channel in, 1 out), or True to download DeepInverse's; None only when
        `denoiser` is replaced by hand or a weight folder is loaded afterwards.
    sigma: standard deviation of the noise of the data, for the images in [0, 1] that the sampler assumes. DeepInverse
        replaces it by `physics.noise_model.sigma` for the schedule when the operator has one.
    zeta, lambda_: DiffPIR's noise injection (0 to 1) and weight of the data fidelity.
    seed: the sample is a function of it; the global random generator is left as it was.
    The run starts from the operator's initial image x0. Complex images are handled as two channels (representation
    "channels"): the denoiser sees real and imaginary parts as separate images.
    """

    def __init__(self, pretrained=None, iterations=20, sigma=0.05, zeta=0.1, lambda_=7.0, seed=0):
        super().__init__()
        self.seed = seed
        with torch.device("meta"):  # its orthogonal initialisation takes minutes, for weights that are never used
            net = DRUNet(in_channels=1, out_channels=1, pretrained=None)
        self.denoiser = net.to_empty(device="cpu")
        if pretrained:
            self.denoiser.load_state_dict(pretrained_state("drunet", pretrained))
            self.loaded.fill_(True)
        self.settings = dict(sigma=sigma, max_iter=iterations, zeta=zeta, lambda_=lambda_)

    def forward(self, x0, y, physics):
        self.check()
        if physics.complex_image:
            y = to_channels(y)
        physics = physics.as_deepinv()
        sampler = Sampler(_PerChannel(self.denoiser), L2(), device=x0.device, **self.settings)
        with torch.random.fork_rng(devices=[x0.device] if x0.is_cuda else []):
            torch.manual_seed(self.seed)
            return sampler(y, physics, x_init=x0)


class _PerChannel(torch.nn.Module):
    """The one-channel denoiser on every channel of the image."""

    def __init__(self, denoiser):
        super().__init__()
        self.denoiser = denoiser

    def forward(self, x, sigma):
        out = self.denoiser(x.flatten(0, 1)[:, None], sigma)
        return out.reshape(x.shape)
