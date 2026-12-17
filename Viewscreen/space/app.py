"""PatternEnhancer 2D demo: undersampled MRI reconstruction of a synthetic phantom. Research use only, not a medical device.

Self-contained (numpy only) so the Space starts fast. It takes no uploads and keeps nothing: every run is computed from
the sliders and the seed. The full PatternEnhancer GUI (`patternenhancer gui`) runs the real models on your own data.
"""
import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

NOTICE = "Research use only. Not a medical device. A synthetic phantom only: no uploads, no patient data, nothing is stored."
N = 128


def phantom(seed, n=N):
    """Ellipses on a disc, values in [0, 1]."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    img = np.where((x / 0.85) ** 2 + (y / 0.9) ** 2 < 1, 0.4, 0.0)
    for _ in range(8):
        cx, cy = rng.uniform(-0.5, 0.5, 2)
        rx, ry = rng.uniform(0.06, 0.3, 2)
        img = np.where(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1, img + rng.uniform(-0.2, 0.4), img)
    return img.clip(0, 1)


def fft2(x):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x), norm="ortho"))


def ifft2(k):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k), norm="ortho"))


def mask1d(fraction, centre, seed, n=N):
    """Phase-encode lines kept: a fully sampled centre plus random lines, to `fraction` of all lines."""
    rng = np.random.default_rng(seed)
    keep = np.zeros(n, bool)
    c = max(2, int(n * centre))
    keep[n // 2 - c // 2:n // 2 + c // 2] = True
    extra = max(0, int(n * fraction) - keep.sum())
    keep[rng.choice(np.flatnonzero(~keep), extra, replace=False)] = True
    return np.broadcast_to(keep[:, None], (n, n))


def tv_reconstruct(y, mask, iterations=200, weight=0.002):
    """Classical baseline, no network: gradient steps on data fit plus a smoothed total variation, starting from zero-filled."""
    x = ifft2(y).real
    for _ in range(iterations):
        grad_fit = ifft2(mask * fft2(x) - y).real
        gx, gy = np.diff(x, axis=0, append=x[-1:]), np.diff(x, axis=1, append=x[:, -1:])
        norm = np.sqrt(gx ** 2 + gy ** 2 + 1e-4)
        div = np.diff(gx / norm, axis=0, prepend=0)[:, :] + np.diff(gy / norm, axis=1, prepend=0)
        x = x - 0.9 * (grad_fit - weight * div)
    return x.clip(0, 1)


def psnr(x, ref):
    return float(10 * np.log10(1 / np.mean((x - ref) ** 2)))


def run(fraction, noise, seed):
    seed = int(seed)
    truth = phantom(seed)
    mask = mask1d(fraction, 0.08, seed)
    y = fft2(truth)
    y = y + noise * np.random.default_rng(seed + 1).standard_normal(y.shape) * (1 + 1j) / np.sqrt(2)
    y = mask * y
    zero_filled = np.abs(ifft2(y)).clip(0, 1)
    baseline = tv_reconstruct(y, mask)
    panels = [("ground truth", truth), ("k-space lines kept", mask.astype(float)),
              (f"zero-filled, PSNR {psnr(zero_filled, truth):.1f} dB", zero_filled),
              (f"TV baseline, PSNR {psnr(baseline, truth):.1f} dB", baseline)]
    fig = Figure(figsize=(12, 3.4))
    for ax, (title, img) in zip(fig.subplots(1, 4), panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    return fig


with gr.Blocks(title="PatternEnhancer 2D demo", analytics_enabled=False) as demo:
    gr.Markdown(f"# PatternEnhancer 2D demo\n**{NOTICE}**")
    with gr.Row():
        fraction = gr.Slider(0.1, 0.6, value=0.3, step=0.05, label="fraction of k-space lines kept")
        noise = gr.Slider(0, 0.3, value=0.05, step=0.01, label="noise")
        seed = gr.Number(1, label="seed (another phantom)", precision=0)
    plot = gr.Plot()
    gr.Button("Reconstruct", variant="primary").click(run, [fraction, noise, seed], plot, api_name="reconstruct")

if __name__ == "__main__":
    demo.launch()
