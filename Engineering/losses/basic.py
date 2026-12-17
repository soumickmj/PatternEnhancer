import torch
from pytorch_msssim import MS_SSIM, SSIM

from . import register_loss

register_loss("l1")(torch.nn.L1Loss)
register_loss("mse")(torch.nn.MSELoss)


class _OneMinus(torch.nn.Module):
    """1 - similarity on images with data range 1 (the original minimised -SSIM: same gradient)."""

    def __init__(self, similarity, channels):
        super().__init__()
        self.similarity, self.channels = similarity, channels

    def forward(self, out, target):
        out, target = (z.abs() if z.is_complex() else z for z in (out, target))
        if out.shape[1] != self.channels:
            raise ValueError(f"this SSIM loss is for {self.channels} channel(s), the image has {out.shape[1]}: give it `channels`, "
                             "or use l1 for (real, imaginary) channels")
        return 1 - self.similarity(out.float(), target.float())  # half precision loses the small variances


@register_loss("ssim")
def ssim_loss(channels=1, dim=2, **kwargs):
    return _OneMinus(SSIM(data_range=1.0, channel=channels, spatial_dims=dim, **kwargs), channels)


@register_loss("msssim")
def msssim_loss(channels=1, dim=2, **kwargs):
    return _OneMinus(MS_SSIM(data_range=1.0, channel=channels, spatial_dims=dim, **kwargs), channels)
