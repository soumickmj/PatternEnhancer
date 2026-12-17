"""Parameter-efficient fine-tuning of the convolutional networks in Bridge/WarpDrives."""
import copy
import re

import torch
from torch.nn.utils import parametrize

from .complex_lora import LowRank

PLAIN = ("full", "partial", "norm")
# what PEFT 0.22 wraps; tests/test_peft.py checks this table against the installed version
ADAPTERS = {"lora": (2, 3), "dora": (2, 3), "ia3": (2, 3), "loha": (2,), "lokr": (2,), "oft": (2,)}
# Unrolled networks: lists of blocks that are the iterations of one algorithm
ITERATION = re.compile(r"(^|.*\.)(primal_blocks|dual_blocks)\.(\d+)\.(.+)")


def _under(name, layers):
    return any(name == layer or name.startswith(f"{layer}.") for layer in layers)


def check_layers(net, layers):
    """Fail on layer names that do not exist: a typing error would otherwise freeze or keep the wrong layers."""
    known = {n for n, _ in net.named_modules()} | {n for n, _ in net.named_parameters()}
    if unknown := [layer for layer in layers if layer not in known]:
        raise ValueError(f"no layer named {', '.join(unknown)} in {type(net).__name__}")


def _norm_parameters(net):
    """Normalisation layers, learned activation slopes and thresholds, every bias, and the primal-dual step sizes."""
    kinds = re.compile(r"(Batch|Instance|Layer|Group)Norm(\dd)?|PReLU|.*modReLU")
    layers = [n for n, m in net.named_modules() if kinds.fullmatch(type(m).__name__)]
    # ".0": torchcomplex can keep the real and imaginary part as two parameters
    return {n for n, _ in net.named_parameters() if _under(n, layers) or re.search(r"(^|\.)(bias|diff_weight)(\.\d)?$", n)}


def _convolutions(net):
    """{name: (spatial dimensions, module)}, without the transposed ones."""
    kinds = ((n, m, re.fullmatch(r"Conv([123])d", type(m).__name__)) for n, m in net.named_modules())
    return {n: (int(kind[1]), m) for n, m, kind in kinds if kind}


def _peft_config(kind, targets, rank, alpha, args):
    import peft  # slow import, only needed here

    size = 8 if rank is None else rank
    args = {**args, "target_modules": "|".join(map(re.escape, targets))}  # a regex: a list would also match suffixes
    if kind in ("lora", "dora"):
        return peft.LoraConfig(r=size, lora_alpha=alpha or size, use_dora=kind == "dora", **args)
    if kind in ("loha", "lokr"):
        config = peft.LoHaConfig if kind == "loha" else peft.LoKrConfig
        return config(r=size, alpha=alpha or size, **args)
    if alpha or (rank and kind == "ia3"):
        raise ValueError(f"{kind} has no {'alpha' if alpha else 'rank'}")
    if kind == "ia3":
        return peft.IA3Config(feedforward_modules=[], **args)
    return peft.OFTConfig(**({"r": rank, "oft_block_size": 0} if rank else {}), **args)


def _add_adapters(net, kind, convs, rank=None, alpha=None, **args):
    real, complex_ = [], []
    for name, (dim, conv) in convs.items():
        if not torch.is_tensor(conv.weight):
            raise ValueError(f"{name} keeps its real and imaginary weights apart: build the network with complex_weights=True")
        if conv.weight.is_complex():
            if kind != "lora" or args:
                raise ValueError(f"{name} is a complex convolution: use lora (with rank and alpha only), norm, partial or full")
            complex_.append(conv)
            continue
        if dim not in ADAPTERS[kind]:
            able = [k for k, dims in ADAPTERS.items() if dim in dims]
            raise ValueError(f"{kind} does not support Conv{dim}d ({name}); use {', '.join([*able, *PLAIN])}")
        if kind in ("lora", "dora") and conv.groups > 1:
            raise ValueError(f"PEFT cannot merge {kind} into the grouped convolution {name}: leave it out with `layers`")
        real.append(name)
    if real:
        from peft import inject_adapter_in_model

        inject_adapter_in_model(_peft_config(kind, real, rank, alpha, args), net)
    size = 8 if rank is None else rank
    for conv in complex_:
        parametrize.register_parametrization(conv, "weight", LowRank(conv.weight, size, alpha or size))


def _share_iterations(net):
    """One set of adapters for all iterations. DoRA's magnitudes stay separate: they start as the norms of each base weight."""
    tied = False
    for name, _ in list(net.named_parameters()):
        match = ITERATION.fullmatch(name)
        if match and match[3] != "0" and net.get_parameter(name).requires_grad and "magnitude" not in name:
            first = net.get_parameter(f"{match[1]}{match[2]}.0.{match[4]}")
            path, leaf = name.rsplit(".", 1)
            setattr(net.get_submodule(path), leaf, first)
            tied = True
    if not tied:
        raise ValueError(f"share_iterations needs several primal_blocks or dual_blocks; {type(net).__name__} has none")


def apply_method(net, method):
    """Prepare `net` in place for fine-tuning; its output does not change. Returns the number of trainable parameters.

    `method["type"]`:
        full      everything
        partial   the layers (name prefixes) listed in `layers`
        norm      normalisation layers, all biases, PReLU slopes, modReLU thresholds and primal-dual `diff_weight`s. The
                  published ReconResNets have instance norm without parameters: there it means biases and PReLUs
        lora, dora, ia3, loha, lokr, oft      adapters on Conv2d and, for the first three, Conv3d; complex ones: lora only
    Options of the adapters: `rank`, `alpha` (default: the rank, so the update has scale 1), `layers` (only there),
    `share_iterations` (one adapter for all iterations of an unrolled network instead of one each), and anything the
    config class in PEFT accepts. No method covers transposed convolutions: `conv_transpose` is "freeze" (default) or
    "train" (fully). `train` lists further layers to train fully, for example new ones.
    """
    method = dict(method)
    kind = method.pop("type")
    layers, train = method.pop("layers", None), list(method.pop("train", []))
    check_layers(net, [*(layers or []), *train])
    net.requires_grad_(False)
    if kind in PLAIN:
        if method or (kind == "partial") != bool(layers):
            raise ValueError("partial needs `layers`" if kind == "partial" and not layers else
                             f"{kind} has no option {', '.join(method) or 'layers'}")
        train += layers or []
        if kind == "full":
            net.requires_grad_(True)
        elif kind == "norm":
            train += _norm_parameters(net)
    elif kind in ADAPTERS:
        share, transposed = method.pop("share_iterations", False), method.pop("conv_transpose", "freeze")
        if transposed not in ("freeze", "train"):
            raise ValueError(f"conv_transpose={transposed!r} is not 'freeze' or 'train'")
        if transposed == "train":
            train += [n for n, m in net.named_modules() if type(m).__name__.startswith("ConvTranspose")]
        whole = {n for n in _convolutions(net) if _under(n, train) or any(_under(t, [n]) for t in train)}
        convs = {n: c for n, c in _convolutions(net).items() if (not layers or _under(n, layers)) and n not in whole}
        if not convs:
            raise ValueError(f"{type(net).__name__} has no convolution to adapt" + (f" under {layers}" if layers else ""))
        _add_adapters(net, kind, convs, **method)
        if share:
            _share_iterations(net)
    else:
        raise ValueError(f"unknown method {kind!r}; known: {', '.join([*PLAIN, *ADAPTERS])}")
    for name, p in net.named_parameters():
        if _under(name, train):
            p.requires_grad_(True)
    count = sum(p.numel() for p in net.parameters() if p.requires_grad)
    if not count:
        raise ValueError(f"method {kind} leaves nothing to train in {type(net).__name__}")
    return count


@torch.no_grad()
def merge(net):
    """State dict for the plain architecture, with the adapters merged into the weights; `net` itself is not changed."""
    state = net.state_dict()
    for name, module in net.named_modules():
        if hasattr(module, "get_base_layer"):
            module = copy.deepcopy(module)
            module.merge(safe_merge=True)
            layer = module.get_base_layer().state_dict()
        elif parametrize.is_parametrized(module):
            layer = {k: v for k, v in module.state_dict().items() if not k.startswith("parametrizations.")}
            layer["weight"] = module.weight
        else:
            continue
        state = {k: v for k, v in state.items() if not k.startswith(f"{name}.")}
        state.update({f"{name}.{k}": v for k, v in layer.items()})
    return state


def adapter_state(net):
    """What a method can change: the trainable parameters, and the buffers (running statistics)."""
    state = net.state_dict()
    names = [n for n, p in net.named_parameters() if p.requires_grad] + [n for n, _ in net.named_buffers() if n in state]
    return {n: state[n] for n in names}


def load_adapter(net, state):
    """Put an `adapter_state` into a network prepared with the same parent and method."""
    expected = adapter_state(net).keys()
    if expected != state.keys():
        raise ValueError(f"the adapter does not fit: {sorted(expected ^ state.keys())[:5]}")
    net.load_state_dict(state, strict=False)
