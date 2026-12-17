"""`patternenhancer explain`: attribution maps of an image-space reconstruction network, with Captum (extra `xai`).

The scalar that is explained is the mean of the output in a region of interest, or the mean absolute error against a reference
image there. The maps are on the input image, the initial image x0.
"""
from pathlib import Path

import torch

from patternenhancer.Bridge.cli import command

METHODS = ("integrated-gradients", "saliency", "occlusion")


def explain(engine, x0, method="integrated-gradients", box=None, reference=None, window=8, steps=16):
    """Attribution of `x0` (1, 1, H, W) to the mean of the engine's output in `box` (top, bottom, left, right), or to the mean
    absolute error of that region against `reference` (1, 1, H, W). Returns a map of the shape of `x0`."""
    try:
        from captum import attr
    except ImportError:
        raise ImportError("explain needs captum: pip install 'patternenhancer[xai]'") from None
    if engine.needs_physics:
        raise ValueError("explain is for networks that see only an image, not the measurements")
    top, bottom, left, right = box or (0, x0.shape[-2], 0, x0.shape[-1])
    peak = x0.abs().max()

    def scalar(x):
        out = engine.reconstruct({"x0": x, "y": None, "meta": {"x0_max": peak.expand(len(x))}})[..., top:bottom, left:right]
        if reference is not None:
            out = (out - reference[..., top:bottom, left:right]).abs()
        return out.mean(dim=(1, 2, 3))

    x0 = x0.clone().requires_grad_(True)
    with torch.enable_grad():
        if method == "integrated-gradients":
            return attr.IntegratedGradients(scalar).attribute(x0, baselines=torch.zeros_like(x0), n_steps=steps).detach()
        if method == "saliency":
            return attr.Saliency(scalar).attribute(x0, abs=False).detach()
        if method == "occlusion":
            return attr.Occlusion(scalar).attribute(x0.detach(), sliding_window_shapes=(1, window, window),
                                                    strides=(1, window // 2 or 1, window // 2 or 1))
    raise ValueError(f"method {method!r} is not one of {METHODS}")


@command("explain", "attribution map of a network's output in a region (Captum)")
def explain_(args):
    from patternenhancer.Bridge.Registry import load_engine
    from patternenhancer.Engineering.datasets import io

    engine, card = load_engine(args.weight)
    if card.setting.dim not in (None, "2d"):
        raise SystemExit(f"{card.id} is a {card.setting.dim} network: `explain` works on single slices, for 2D networks")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    engine.to(device)
    volume = io.read(args.input)
    if volume.format == "h5":
        raise SystemExit(f"{args.input} is a sample of `simulate`: give the input image of the network (its `x0`) as NIfTI or NPY")
    x0 = volume.data[args.slice][None, None].float().to(device)
    reference = None
    if args.reference:
        reference = io.read(args.reference).data[args.slice][None, None].float().to(device)
    amap = explain(engine, x0, args.method, args.target, reference, args.window, args.steps)[0, 0].cpu()
    data = torch.zeros_like(volume.data, dtype=torch.float32)
    data[args.slice] = amap
    print(io.write(volume.with_data(data), Path(args.output)))
    if args.png:
        from PIL import Image

        scale = amap.abs().max().clamp_min(1e-12)
        Image.fromarray((127.5 + 127.5 * (amap / scale)).byte().numpy()).save(args.png)  # 128 = no attribution
        print(args.png)


def _arguments(p):
    p.add_argument("--weight", required=True, help="weight id or folder (image-space network)")
    p.add_argument("--input", required=True, help="image file or DICOM folder that the weight could be run on")
    p.add_argument("--slice", type=int, required=True, help="index along the first axis of the volume")
    p.add_argument("--method", choices=METHODS, default=METHODS[0], help="how the attribution is computed")
    p.add_argument("--target", type=int, nargs=4, metavar=("TOP", "BOTTOM", "LEFT", "RIGHT"),
                   help="region whose mean output is explained (default: the whole slice)")
    p.add_argument("--reference", help="explain the error against this image instead of the output")
    p.add_argument("--output", required=True, help="NIfTI (or the input's format): the map in the explained slice, zero elsewhere")
    p.add_argument("--png", help="also a PNG of the map, grey = no attribution")
    p.add_argument("--window", type=int, default=8, help="occlusion window (pixels)")
    p.add_argument("--steps", type=int, default=16, help="integrated gradients: interpolation steps")
    p.add_argument("--device", help="cuda, cuda:1 or cpu; default: the GPU if there is one")


explain_.arguments = _arguments
