"""Structure losses of the Beyond Nyquist super-resolution code: Sobel gradient maps, the mixed gradient loss, SSIM3D.

Original: superres training/losses/{mixed_gradient_loss,pytorch_ssim}/__init__.py (github.com/venkatesh-thiru/SuperRes) and
`_custom_sobel`/`_generate_edges` of SPSR_GG.py. The Sobel kernel is the original's inverse-distance one,
`offset / |offset|^2` along an axis, for 2 or 3 dimensions (in 2D with size 3 it is the classic Sobel kernel over 2).
Changes: the original `mixed_gradient_loss` instantiated `L1Loss(edge1, edge2)` with tensors and returned a similarity for
SSIM, so it never worked; this one is the paper's MGL = MSE + lambda_G * mGE, the mGE being the MSE of the gradient maps.
"""
from functools import cache

import torch
import torch.nn.functional as F
from torch import nn

from . import register_loss


@cache
def _sobel_kernels(dim, size):
    """(dim, 1, size, ..., size) float64: the derivative along each axis."""
    grids = torch.meshgrid(*([torch.arange(size, dtype=torch.float64) - (size - 1) / 2] * dim), indexing="ij")
    r2 = sum(g**2 for g in grids)
    r2[r2 == 0] = 1  # the centre has offset 0 along every axis, so its weight is 0 whatever r2 is
    return torch.stack([g / r2 for g in grids]).unsqueeze(1)


def sobel_edges(x, size=3):
    """Gradient magnitude of `(B, C, *spatial)`, 2D or 3D, zero padded, every channel on its own."""
    dim = x.dim() - 2
    kernels = _sobel_kernels(dim, size).to(x)
    conv = getattr(F, f"conv{dim}d")
    flat = x.reshape(-1, 1, *x.shape[2:])
    grads = conv(flat, kernels, padding=(size - 1) // 2)
    square = grads.pow(2).sum(1, keepdim=True)
    flat = square == 0  # the derivative of sqrt(0) is infinite, and the gradient would be NaN
    return square.masked_fill(flat, 1).sqrt().masked_fill(flat, 0).reshape(x.shape)


@register_loss("mixed-gradient")
class MixedGradient(nn.Module):
    """MSE + `lam` * MSE of the Sobel gradient maps. The paper does not give lambda_G: 1 is a placeholder."""

    def __init__(self, lam=1.0, sobel_size=3):
        super().__init__()
        self.lam = lam
        self.sobel_size = sobel_size

    def forward(self, out, target):
        return F.mse_loss(out, target) + self.lam * F.mse_loss(sobel_edges(out, self.sobel_size),
                                                               sobel_edges(target, self.sobel_size))


@register_loss("ssim3d-legacy")
class SSIM3DLegacy(nn.Module):
    """1 - SSIM3D of superres `pytorch_ssim` (Gaussian window 11, sigma 1.5, data range 1) for the losses of that paper.

    The map is computed with zero padding and averaged over the whole volume, borders included; `ssim` with `dim=3`
    (pytorch-msssim) only keeps the valid part, so the two differ by the border voxels.
    """

    def __init__(self, window_size=11, sigma=1.5):
        super().__init__()
        x = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-x**2 / (2 * sigma**2))
        g = g / g.sum()
        self.register_buffer("window", (g[:, None, None] * g[None, :, None] * g[None, None, :])[None, None], persistent=False)
        self.pad = window_size // 2

    def forward(self, out, target):
        out, target = out.float(), target.float()
        window = self.window.expand(out.shape[1], 1, *self.window.shape[2:])

        def blur(t):
            return F.conv3d(t, window, padding=self.pad, groups=out.shape[1])

        mu1, mu2 = blur(out), blur(target)
        sigma1 = blur(out * out) - mu1**2
        sigma2 = blur(target * target) - mu2**2
        sigma12 = blur(out * target) - mu1 * mu2
        c1, c2 = 0.01**2, 0.03**2
        ssim_map = ((2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)) / ((mu1**2 + mu2**2 + c1) * (sigma1 + sigma2 + c2))
        return 1 - ssim_map.mean()
