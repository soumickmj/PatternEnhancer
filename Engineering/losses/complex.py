"""Losses for complex images and the restoration loss.

`rmse` and `restoration` are ports of pd-unet-mri `losses/rmse_loss.py` and `losses/restoration_loss.py` (MIT, Soumick
Chatterjee); `restoration` uses pytorch-msssim instead of piq. `complex-l1` follows the Sci Rep 2025 Fourier-PD paper.
"""
import torch
from pytorch_msssim import MS_SSIM

from . import register_loss


@register_loss("complex-l1")
class ComplexL1(torch.nn.Module):
    """mean(|Re(out - target)|) + mean(|Im(out - target)|); a real input has no imaginary part."""

    def forward(self, out, target):
        d = out - target
        return d.real.abs().mean() + (d.imag.abs().mean() if d.is_complex() else 0)


@register_loss("magnitude-phase")
class MagnitudePhase(torch.nn.Module):
    """L1 of the magnitudes + `weight` * mean of |angle(out * conj(target))| (wrapped phase), phase where the target is not 0."""

    def __init__(self, weight=1.0):
        super().__init__()
        self.weight = weight

    def forward(self, out, target):
        phase = torch.angle(out * target.conj()).abs()
        mask = target.abs() > 0
        return (out.abs() - target.abs()).abs().mean() + self.weight * (phase[mask].mean() if mask.any() else 0)


@register_loss("rmse")
class RMSE(torch.nn.Module):
    def forward(self, out, target):
        return torch.nn.functional.mse_loss(out, target).sqrt()


@register_loss("restoration")
class Restoration(torch.nn.Module):
    """alpha * (1 - MS-SSIM of the output clamped to [0, data_range]) + (1 - alpha) * L1 map smoothed by the gaussian window
    (valid convolution, as in the original). Default alpha is the one the original scripts use."""

    def __init__(self, alpha=0.02 / (0.02 + 0.001), data_range=1.0, channels=1, win_size=11, win_sigma=1.5):
        super().__init__()
        self.alpha, self.data_range = alpha, data_range
        self.msssim = MS_SSIM(data_range=data_range, size_average=True, win_size=win_size, win_sigma=win_sigma,
                              channel=channels)
        g = torch.exp(-((torch.arange(win_size) - win_size // 2) ** 2) / (2 * win_sigma ** 2))
        g = g / g.sum()
        self.register_buffer("window", (g[:, None] * g[None]).repeat(channels, 1, 1, 1), persistent=False)

    def forward(self, out, target):
        ms = 1 - self.msssim(out.float().clamp(0, self.data_range), target.float())
        l1 = torch.nn.functional.conv2d((out - target).abs(), self.window.to(out), groups=out.shape[1]).mean()
        return self.alpha * ms + (1 - self.alpha) * l1
