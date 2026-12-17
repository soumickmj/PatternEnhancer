import pytest
import torch
import torchcomplex.nn as cnn
from torch import nn
from torch.nn.utils import parametrize

from patternenhancer.Bridge.Registry import build_model
from patternenhancer.Engineering.peft import adapter_state, apply_method, load_adapted, load_adapter, merge
from patternenhancer.Engineering.peft.complex_lora import LowRank
from patternenhancer.Engineering.peft.methods import ADAPTERS

SMALL = {"res_blocks": 1, "starting_nfeatures": 4}
METHODS = [{"type": "full"}, {"type": "partial", "layers": ["finalconv"]}, {"type": "norm"},
           *({"type": t} for t in ADAPTERS), {"type": "lora", "rank": 3, "alpha": 6, "conv_transpose": "train"},
           {"type": "oft", "rank": 4}]


def resnet(**kwargs):
    torch.manual_seed(0)
    return build_model("reconresnet", **SMALL, **kwargs).eval()


def perturb(net):
    """Stands for training: moves every trainable parameter and nothing else."""
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in net.parameters():
            if p.requires_grad:
                p += 0.05 * torch.randn(p.shape, dtype=p.dtype, generator=generator)


@pytest.mark.parametrize("is3D", [False, True], ids=["2d", "3d"])
@pytest.mark.parametrize("method", METHODS, ids=lambda m: "-".join(str(v) for v in m.values()))
@torch.no_grad()
def test_every_method_starts_equal_and_merges(method, is3D):
    x = torch.rand(2, 1, *[8 if is3D else 16] * (3 if is3D else 2))
    net, plain = resnet(is3D=is3D), resnet(is3D=is3D)
    if (3 if is3D else 2) not in ADAPTERS.get(method["type"], (2, 3)):
        with pytest.raises(ValueError, match=f"{method['type']} does not support Conv3d .*use lora, dora, ia3, full"):
            apply_method(net, method)
        return
    count = apply_method(net, method)
    assert count == sum(t.numel() for t in adapter_state(net).values())
    assert (net(x) - plain(x)).abs().max() < 1e-5
    perturb(net)
    out = net(x)
    assert (out - plain(x)).abs().max() > 1e-3
    frozen = resnet(is3D=is3D)
    plain.load_state_dict(merge(net))  # strict: the plain architecture has no other tensors
    assert (out - plain(x)).abs().max() < 1e-5
    assert torch.equal(net(x), out)  # merging left the adapted network alone

    apply_method(frozen, method)
    load_adapter(frozen, adapter_state(net))
    assert torch.equal(frozen(x), out)


def test_table_lists_what_the_installed_peft_supports():
    """Fails when a new PEFT version covers more convolutions, or fewer, than ADAPTERS says."""
    import peft

    configs = {"lora": peft.LoraConfig, "ia3": peft.IA3Config, "loha": peft.LoHaConfig, "lokr": peft.LoKrConfig,
               "oft": peft.OFTConfig}
    for name, config in configs.items():
        for dim, conv in ((2, nn.Conv2d), (3, nn.Conv3d)):
            args = {"feedforward_modules": []} if name == "ia3" else {}
            try:
                peft.inject_adapter_in_model(config(target_modules="0", **args), nn.Sequential(conv(8, 8, 3)))
                supported = True
            except TypeError:
                supported = False
            assert supported == (dim in ADAPTERS[name]), (name, dim)


def test_what_each_method_trains():
    net = resnet()
    apply_method(net, {"type": "norm"})
    assert {n.rsplit(".", 1)[1] for n in adapter_state(net)} == {"bias", "weight"}
    prelus = {n for n, m in net.named_modules() if isinstance(m, nn.PReLU)}
    assert {n.rsplit(".", 1)[0] for n in adapter_state(net) if n.endswith("weight")} == prelus

    net = resnet()
    apply_method(net, {"type": "lora", "layers": ["resblocks"], "train": ["intialConv"]})
    assert all(n.startswith("intialConv") or "lora_" in n and n.startswith("resblocks") for n in adapter_state(net))
    assert not isinstance(net.upsam[0].conv_block[0], nn.Conv2d) and not net.upsam[0].conv_block[0].weight.requires_grad


@pytest.mark.parametrize("method,message", [
    ({"type": "lora", "layers": ["resblock"]}, "no layer named resblock"), ({"type": "partial"}, "needs `layers`"),
    ({"type": "norm", "rank": 4}, "no option rank"), ({"type": "ia3", "rank": 4}, "ia3 has no rank"),
    ({"type": "lora", "conv_transpose": "yes"}, "conv_transpose"), ({"type": "prompt"}, "unknown method"),
    ({"type": "lora", "share_iterations": True}, "primal_blocks")])
def test_wrong_methods_are_refused(method, message):
    with pytest.raises(ValueError, match=message):
        apply_method(resnet(), method)


# ---- complex convolutions

def complex_convs():
    torch.manual_seed(0)
    args = {"stride": 2, "padding": 1}
    return {"torchcomplex2d": (cnn.Conv2d(4, 6, 3, **args), 2), "torchcomplex3d": (cnn.Conv3d(4, 6, 3, **args), 3),
            "native2d": (nn.Conv2d(4, 6, 3, padding_mode="circular", dtype=torch.cfloat, **args), 2),
            "native3d": (nn.Conv3d(4, 6, 3, dtype=torch.cfloat, **args), 3),
            "grouped": (nn.Conv2d(4, 6, 3, groups=2, dtype=torch.cfloat, **args), 2)}


@pytest.mark.parametrize("name", complex_convs())
@torch.no_grad()
def test_complex_lora_is_an_explicit_low_rank_update(name):
    conv, dim = complex_convs()[name]
    before = conv.weight.clone()
    x = torch.randn(2, 4, *[8] * dim, dtype=torch.cfloat)
    plain = conv(x)
    rank, alpha = 2, 3.0
    parametrize.register_parametrization(conv, "weight", LowRank(conv.weight, rank, alpha))
    assert torch.equal(conv(x), plain)

    a = torch.randn(rank, before[0].numel(), dtype=torch.cfloat)
    b = torch.randn(len(before), rank, dtype=torch.cfloat)
    low = conv.parametrizations.weight[0]
    low.lora_A.copy_(a), low.lora_B.copy_(b)
    # (b a) written out with real matrices only
    real, imag = b.real @ a.real - b.imag @ a.imag, b.real @ a.imag + b.imag @ a.real
    update = alpha / rank * torch.complex(real, imag)
    assert torch.linalg.matrix_rank(update) == rank
    convolve = {2: nn.functional.conv2d, 3: nn.functional.conv3d}[dim]
    pad = getattr(conv, "padding_mode", "zeros") != "zeros"
    inp = nn.functional.pad(x, [1] * 2 * dim, mode="circular") if pad else x
    extra = convolve(inp, update.view_as(before), stride=2, padding=0 if pad else 1, groups=conv.groups)
    out = conv(x)
    assert (out - plain - extra).abs().max() < 1e-5 * out.abs().max() and extra.abs().max() > 0.1

    parametrize.remove_parametrizations(conv, "weight", leave_parametrized=True)  # merge
    assert torch.equal(conv(x), out) and isinstance(conv.weight, nn.Parameter)
    parametrize.register_parametrization(conv, "weight", LowRank(before, rank, alpha))
    conv.parametrizations.weight.original.copy_(before)
    conv.parametrizations.weight[0].lora_B.copy_(b)
    parametrize.remove_parametrizations(conv, "weight", leave_parametrized=False)  # unmerge
    assert torch.equal(conv.weight, before)


class Unrolled(nn.Module):
    """The layout of Bridge/WarpDrives/PDUNet: one real and one complex block per iteration."""

    def __init__(self, iterations=3):
        super().__init__()
        self.primal_blocks = nn.ModuleList(nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.Conv2d(4, 1, 3, padding=1))
                                           for _ in range(iterations))
        self.dual_blocks = nn.ModuleList(nn.Sequential(cnn.Conv2d(1, 4, 3, padding=1), cnn.AdaptiveCmodReLU(4),
                                                       cnn.Conv2d(4, 1, 3, padding=1)) for _ in range(iterations))

    def forward(self, x):
        for primal, dual in zip(self.primal_blocks, self.dual_blocks):
            x = x + primal(dual(torch.complex(x, x)).abs())
        return x


@pytest.mark.parametrize("method", [{"type": "lora"}, {"type": "lora", "share_iterations": True},
                                    {"type": "norm"}], ids=["each", "shared", "norm"])
def test_unrolled_real_and_complex(method):
    torch.manual_seed(0)
    net, plain = Unrolled(), Unrolled()
    plain.load_state_dict(net.state_dict())
    x = torch.rand(1, 1, 12, 12)
    apply_method(net, method)
    assert (net(x) - plain(x)).abs().max() < 1e-5
    optimiser = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-2)
    losses = []
    for _ in range(5):
        optimiser.zero_grad()
        losses.append((net(x) - x).square().mean())
        losses[-1].backward()
        optimiser.step()
    assert losses[-1] < losses[0]
    names = {n for n, p in net.named_parameters() if p.requires_grad}
    if method["type"] == "norm":
        assert any("threshold" in n for n in names) and not any(n.endswith("weight") for n in names)
    else:
        assert any("primal_blocks.1" in n for n in names) != method.get("share_iterations", False)
    plain.load_state_dict(merge(net))
    assert (net(x) - plain(x)).abs().max() < 1e-5


def test_complex_layers_refuse_other_adapters():
    with pytest.raises(ValueError, match="is a complex convolution: use lora"):
        apply_method(Unrolled(), {"type": "dora"})
    with pytest.raises(ValueError, match="complex_weights=True"):
        apply_method(nn.Sequential(cnn.Conv2d(1, 1, 3, complex_weights=False)), {"type": "lora"})


# ---- another architecture than the parent's

def test_adapt_to_two_channels():
    parent, net = resnet(), resnet(in_channels=2)
    with pytest.raises(ValueError, match=r"intialConv.1.weight: parent \(4, 1, 7, 7\), network \(4, 2, 7, 7\)"):
        load_adapted(net, parent.state_dict())
    with pytest.raises(ValueError, match="no layer named intialConv.9"):
        load_adapted(net, parent.state_dict(), reinit=["intialConv.9"])
    with torch.no_grad():
        for p in parent.parameters():
            p += 1
    fresh = net.intialConv[1].weight.clone()
    load_adapted(net, parent.state_dict(), reinit=["intialConv.1"])
    assert torch.equal(net.intialConv[1].weight, fresh)
    for name, tensor in net.state_dict().items():
        assert name.startswith("intialConv.1.") or torch.equal(tensor, parent.state_dict()[name]), name


def test_adapt_lists_every_mismatch():
    with pytest.raises(ValueError) as error:
        load_adapted(resnet(in_channels=2, out_channels=2), {**resnet().state_dict(), "old.weight": torch.ones(1)})
    assert all(name in str(error.value) for name in ("intialConv.1.weight", "finalconv.1.weight", "finalconv.1.bias", "old.weight"))


@pytest.mark.parametrize("mode,kwargs,exact", [
    ("centre", {}, True), ("centre", {"upinterp_algo": "sinc", "is_replicatepad": 1}, True),
    ("mean", {"updown_blocks": 0}, True), ("mean", {}, False)])
@torch.no_grad()
def test_inflate_gives_the_2d_result_on_a_depth_constant_volume(mode, kwargs, exact):
    flat, deep = resnet(**kwargs), resnet(is3D=True, **kwargs)
    load_adapted(deep, flat.state_dict(), inflate_mode=mode)
    x = torch.rand(1, 1, 16, 16)
    error = (deep(x[:, :, None].expand(-1, -1, 8, -1, -1)) - flat(x)[:, :, None]).abs().max()
    # the documented limit of "mean": zero padding beyond the first and last slice
    assert error < 1e-5 if exact else error > 1e-3


@pytest.mark.parametrize("two,three", [
    (nn.Conv2d(2, 3, 3, stride=2, padding=1), nn.Conv3d(2, 3, 3, stride=2, padding=1)),
    (nn.ConvTranspose2d(2, 3, 3, 2, 1, 1), nn.ConvTranspose3d(2, 3, 3, 2, 1, 1))], ids=["strided", "transposed"])
@torch.no_grad()
def test_inflate_mean_is_exact_inside_the_volume(two, three):
    load_adapted(nn.Sequential(three), {f"0.{k}": v for k, v in two.state_dict().items()}, inflate_mode="mean")
    x = torch.rand(1, 2, 8, 8)
    out = three(x[:, :, None].expand(-1, -1, 12, -1, -1))[:, :, 1:-1]
    assert (out - two(x)[:, :, None]).abs().max() < 1e-5
