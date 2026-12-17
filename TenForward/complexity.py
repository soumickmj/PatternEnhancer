"""`patternenhancer profile`: parameters, MACs, peak memory and time per input of an architecture or a weight."""
import json
import time

import torch
import yaml

from patternenhancer.Bridge.cli import command


def profile(net, shape, device="cpu", repeats=5):
    """Dict for one forward pass of an image model `net(x)` on a zeros input of `shape` (B, C, ...).

    MACs are half the FLOPs counted by torch.utils.flop_counter (convolutions and matrix products only).
    Peak memory is the CUDA peak allocation, None on the CPU. Time is the median of `repeats` after one warm-up.
    """
    from torch.utils.flop_counter import FlopCounterMode

    net = net.to(device).eval()
    x = torch.zeros(shape, device=device)
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    with torch.no_grad():
        with FlopCounterMode(display=False) as counter:
            net(x)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        for _ in range(repeats + 1):
            sync()
            start = time.perf_counter()
            net(x)
            sync()
            times.append(time.perf_counter() - start)
    return {"parameters": sum(p.numel() for p in net.parameters()), "macs": counter.get_total_flops() / 2,
            "peak_memory_mb": torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.startswith("cuda") else None,
            "seconds": sorted(times[1:])[repeats // 2], "input_shape": list(shape), "device": device}


@command("profile", "parameters, MACs, peak memory and time of an architecture or a weight")
def profile_(args):
    if bool(args.arch) == bool(args.weight):
        raise SystemExit("give exactly one of --arch and --weight")
    if args.arch:
        from patternenhancer.Bridge.Registry import build_model

        net = build_model(args.arch, **{k: yaml.safe_load(v) for k, v in (p.split("=", 1) for p in args.param)})
    else:
        from patternenhancer.Bridge.Registry import load_engine

        net = load_engine(args.weight)[0].net
    result = profile(net, tuple(args.shape), args.device, args.repeats)
    print(json.dumps(result, indent=2))


def _arguments(p):
    p.add_argument("--arch", help="architecture name or legacy modelID (see `patternenhancer list`)")
    p.add_argument("--param", action="append", default=[], metavar="KEY=VALUE", help="constructor argument (repeatable)")
    p.add_argument("--weight", help="weight id or folder")
    p.add_argument("--shape", type=int, nargs="+", default=[1, 1, 256, 256], help="input shape, for example 1 1 256 256")
    p.add_argument("--device", default="cpu", help="cpu, cuda or cuda:1")
    p.add_argument("--repeats", type=int, default=5, help="timed runs after a warm-up")


profile_.arguments = _arguments
