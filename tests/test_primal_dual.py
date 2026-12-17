"""PD-Net, PD-UNet and their Fourier variants against the eight original files."""
import sys
from inspect import signature
from types import ModuleType, SimpleNamespace

import pytest
import torch

from patternenhancer.Bridge.Registry import build_model, get_arch
from patternenhancer.Engineering.physics.base import Operator, build_physics
from patternenhancer.Engineering.physics.fft import centre_crop, centre_pad, fftc, ifftc

# modelID -> (original file, arguments), from NCC1701 Bridge/AuxiliaryEngines/ReconEngine.py
CONV = {"n_primary": 5, "n_dual": 5, "n_iterations": 10, "use_original_block": True, "use_original_init": True}
UNET = {"n_primary": 4, "n_dual": 5, "n_iterations": 2, "use_original_block": False, "use_original_init": False}
BIG = {**UNET, "n_primary": 5, "n_iterations": 10}
COMPLEX = {"use_complex_primal": True, "return_abs": True}
FOURIER = {
    3: ("pd", {**CONV, **COMPLEX}), 4: ("pd", CONV), 5: ("pd", UNET), 11: ("pd", {**UNET, **COMPLEX}),
    6: ("pd2", {**CONV, **COMPLEX, "residuals": False}), 7: ("pd2", {**UNET, "residuals": False, "return_abs": True}),
    33: ("pd_crelu", {**CONV, **COMPLEX}), 44: ("pd_crelu", CONV), 55: ("pd_crelu", UNET),
    111: ("pd_crelu", {**UNET, **COMPLEX}), 555: ("pd_crelu", BIG), 1111: ("pd_crelu", {**BIG, **COMPLEX}),
    556: ("pd_crelu_largekern", {**BIG, "n_iterations": 5, "kernel_size": 21}),
}


def randomise(net, seed=0):
    """A fresh network returns its initial image, because the primal weights start at 0: that would test nothing."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name.endswith("diff_weight"):
                p.copy_(0.3 + 0.4 * torch.rand(p.shape, generator=generator))
        for name, b in net.named_buffers():
            if name.endswith("running_mean"):
                b.copy_(0.1 * torch.rand(b.shape, generator=generator))
            elif name.endswith("running_var"):
                b.mul_(1.5)
    return net


def double(*tensors_or_nets):
    """Double precision separates a wrong port from rounding, which the iterations amplify (most in modelID 6)."""
    def convert(t):
        return t.to(torch.cdouble if t.is_complex() else torch.double if t.is_floating_point() else t.dtype)

    for item in tensors_or_nets:
        if isinstance(item, torch.nn.Module):  # Module.double() skips complex parameters
            for t in (*item.parameters(), *item.buffers()):
                t.data = convert(t.data)
    return [t if isinstance(t, torch.nn.Module) else convert(t) for t in tensors_or_nets]


def assert_same(want, got, tolerance=1e-10):
    assert want.shape == got.shape and want.dtype == got.dtype
    assert want.std() > 1000 * tolerance and want.std() > 1e-4
    assert (want - got).abs().max() < tolerance


def fourier_original(legacy, model_id, **kwargs):
    legacy("NCC1701")
    from importlib import import_module

    file, arguments = FOURIER[model_id]
    cls = import_module(f"Bridge.WarpDrives.PDUNet.{file}").PrimalDualNetwork
    return cls(g_normtype="magmax", transform="Fourier", **{**arguments, **kwargs})


@pytest.mark.legacy
def test_model_ids_have_the_original_parameters(legacy):
    for model_id in FOURIER:
        with torch.device("meta"):
            nets = fourier_original(legacy, model_id), build_model(str(model_id))
        shapes = [{k: (v.shape, v.dtype) for k, v in net.state_dict().items()} for net in nets]
        assert shapes[0] == shapes[1], model_id


@pytest.mark.legacy
@pytest.mark.parametrize("model_id", FOURIER)
def test_fourier_equals_original(legacy, model_id):
    torch.manual_seed(model_id)
    original = randomise(fourier_original(legacy, model_id, n_iterations=2)).eval()
    port = build_model(str(model_id), n_iterations=2).eval()
    port.load_state_dict(original.state_dict())

    # 10 and 12 are not divisible by 8, so that the U-Nets pad
    physics = build_physics({"type": "cartesian", "img_size": (10, 12), "mask": torch.rand(10, 12) > 0.5})
    y = physics.A(torch.rand(1, 1, 10, 12, dtype=torch.cfloat))
    original, port, y = double(original, port, y)
    x0 = physics.init(y)
    with torch.no_grad():
        assert_same(original(x0.abs(), y), port(x0.abs(), y=y, physics=physics))
        if model_id != 7:  # that original fails on complex initial images
            assert_same(original(x0, y), port(x0, y=y, physics=physics))


class Projector(Operator):
    """Random linear maps (image -> measurements and back) in the layout of the contract."""

    def __init__(self, image, sino, filtered=lambda y: y):
        super().__init__()
        self.image, self.sino, self.filtered = image, sino, filtered
        n, m = torch.Size(image).numel(), torch.Size(sino).numel()
        self.forward_map = torch.randn(m, n, dtype=torch.double) / n**0.5
        self.backward_map = torch.randn(n, m, dtype=torch.double) / m**0.5

    def transform(self, x):
        return (x.double().flatten(2) @ self.forward_map.T).unflatten(2, self.sino)

    def backproject(self, y):
        return (self.filtered(y).flatten(2) @ self.backward_map.T).unflatten(2, self.image)


def fake_torch_radon(monkeypatch):
    def module(name, **attributes):
        m = ModuleType(name)
        m.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, m)

    class FourierFilters:  # numpy in one original, a tensor with a trailing axis in the other
        @staticmethod
        def construct_fourier_filter(size, name):
            assert name == "hann"
            return torch.linspace(0.5, 2, size // 2 + 1).numpy()

        def get(self, size, name, device):
            return torch.from_numpy(self.construct_fourier_filter(size, name))[None, None, :, None]

    module("torch_radon", RadonFanbeam=object, ConeBeam=object)
    module("torch_radon.radon", RadonFanbeam=object, ParallelBeam=object, ConeBeam=object)
    module("torch_radon.volumes", Volume2D=object, Volume3D=object)
    module("torch_radon.filtering", FourierFilters=FourierFilters)


KINDS = [({**CONV, "n_iterations": 2}, "pd-net"), (UNET, "pd-unet")]


@pytest.mark.legacy
@pytest.mark.parametrize("kwargs,name", KINDS)
def test_ct_equals_original(legacy, monkeypatch, kwargs, name):
    legacy("pd-unet-ct")
    fake_torch_radon(monkeypatch)
    from models.primal_dual import PrimalDualNetwork
    from utilities.datasets import SpaceNormalization
    from utilities.transforms import filter_sinogram

    torch.manual_seed(0)
    physics = Projector((18, 18), (13, 9), lambda y: filter_sinogram(y.transpose(-1, -2), "hann").transpose(-1, -2))
    plain = Projector((18, 18), (13, 9))
    plain.forward_map, plain.backward_map = physics.forward_map, physics.backward_map
    radon = SimpleNamespace(  # torch_radon sinograms are (angles, detectors)
        forward=lambda x: plain.transform(x).transpose(-1, -2),
        backprojection=lambda y: plain.backproject(y.transpose(-1, -2)))
    original = randomise(PrimalDualNetwork(radon, norm=SpaceNormalization(4.5, 0.5), **kwargs)).eval()
    port = build_model(name, n_iterations=2, image_factor=0.5).eval()
    port.load_state_dict(original.state_dict())
    y, x0 = torch.randn(2, 1, 13, 9) * torch.tensor([1.0, 3.0]).view(2, 1, 1, 1) + 2, torch.rand(2, 1, 18, 18)
    original, port, x0, y = double(original, port, x0, y)
    with torch.no_grad():
        assert_same(original(y, x0), port(x0, y=y, physics=physics), 1e-7)  # the original filter is single precision


@pytest.mark.legacy
@pytest.mark.parametrize("kwargs,name", KINDS)
def test_radial_mri_equals_original(legacy, monkeypatch, kwargs, name):
    legacy("pd-unet-mri")
    torch.manual_seed(0)
    physics = Projector((18, 18), (13, 9))
    radon = ModuleType("pytorch_radon")
    radon.Radon = lambda *args, **kw: physics.transform  # sinograms are (detectors, angles), like ours
    radon.IRadon = lambda *args, **kw: physics.backproject
    filters = ModuleType("pytorch_radon.filters")
    filters.HannFilter = object
    monkeypatch.setitem(sys.modules, "pytorch_radon", radon)
    monkeypatch.setitem(sys.modules, "pytorch_radon.filters", filters)
    from models.primal_dual import PrimalDualNetwork

    original = randomise(PrimalDualNetwork(18, list(range(9)), **kwargs)).eval()
    port = build_model(name, n_iterations=2).eval()
    port.load_state_dict(original.state_dict())
    y, x0 = torch.randn(2, 1, 13, 9) + 2, torch.rand(2, 1, 18, 18)
    original, port, x0, y = double(original, port, x0, y)
    with torch.no_grad():
        assert_same(original(y, x0), port(x0, y=y, physics=physics))


@pytest.mark.legacy
@pytest.mark.parametrize("kwargs,name", KINDS)
def test_cone_beam_equals_original(legacy, monkeypatch, kwargs, name):
    legacy("pd-unet-conebeam")
    fake_torch_radon(monkeypatch)
    from models.primal_dual import PrimalDualNetwork
    from utilities.ct_utils import fdk_reconstruction
    from utilities.transforms import SpaceNormalization

    torch.manual_seed(0)
    image, sino = (8, 9, 10), (5, 6, 7)  # rows, angles, columns; the original has (angles, rows, columns)
    plain = Projector(image, sino)
    radon = SimpleNamespace(
        forward=lambda x: plain.transform(x).transpose(2, 3),
        backprojection=lambda y: plain.backproject(y.transpose(2, 3)),
        projection=SimpleNamespace(cfg=SimpleNamespace(det_spacing_v=1.2, s_dist=160.0, d_dist=240.0)))
    physics = SimpleNamespace(transform=plain.transform,
                              backproject=lambda y: fdk_reconstruction(y.transpose(2, 3), radon, "hann"))
    original = randomise(PrimalDualNetwork(radon, norm=SpaceNormalization(4.5, 0.5), **kwargs)).eval()
    port = build_model(name, dim=3, n_iterations=2, image_factor=0.5, y_norm="zscore-column").eval()
    port.load_state_dict(original.state_dict())
    y, x0 = torch.randn(2, 1, *sino) + 2, torch.rand(2, 1, *image)
    original, port, x0, y = double(original, port, x0, y)
    with torch.no_grad():
        assert_same(original(y.transpose(2, 3), x0), port(x0, y=y, physics=physics), 1e-7)


def test_parameter_counts_of_the_paper():
    """Table 9 of the Neural Networks paper."""
    assert sum(p.numel() for p in build_model("pd-unet").parameters()) == 3_625_764
    assert sum(p.numel() for p in build_model("pd-net").parameters()) == 253_320


@pytest.mark.parametrize("name", ["pd-net", "pd-unet", "fourier-pdnet", "fourier-pdunet"])
def test_initial_values(name):
    net = build_model(name)
    assert all((b.diff_weight == 1).all() for b in net.dual_blocks)
    assert all((b.diff_weight == 0).all() for b in net.primal_blocks)
    assert all((m.conv.bias == 0).all() for m in net.modules() if type(m).__name__ == "PadConv")
    assert get_arch(name)[0].capability.needs_physics
    assert signature(get_arch(name)[0].factory).parameters["n_primary"].default == net.n_primary


class Downsample(Operator):
    """Super-resolution by 2 along the first axis, whose measurement is an image, or its Fourier transform."""

    def __init__(self, size, fourier):
        super().__init__()
        self.size, self.fourier = size, fourier

    def A(self, x, **kwargs):
        if self.fourier:
            return centre_crop(fftc(x, (-3, -2, -1)), (self.size[0] // 2, *self.size[1:]), (-3, -2, -1))
        return (x[:, :, ::2] + x[:, :, 1::2]) / 2

    def A_adjoint(self, y, **kwargs):
        if self.fourier:
            return ifftc(centre_pad(y, self.size, (-3, -2, -1)), (-3, -2, -1))
        return y.repeat_interleave(2, 2) / 2


SR = [("pd-net", False, {"n_iterations": 2}), ("pd-unet", False, {}), ("fourier-pdunet", True, {}),
      ("fourier-pdnet", True, {"n_iterations": 2, "primal_padding": "replicate"}),
      ("fourier-pdunet", True, {"complex_primal": True})]


@pytest.mark.parametrize("name,fourier,kwargs", SR)
def test_3d_super_resolution_and_gradients(name, fourier, kwargs):
    """Image and measurement grids differ; every parameter is trained."""
    torch.manual_seed(0)
    physics = Downsample((16, 9, 8), fourier)
    x = torch.rand(2, 1, 16, 9, 8) - 0.5
    y = physics.A(x)
    net = randomise(build_model(name, dim=3, angular_padding="replicate", **kwargs))
    out = net(torch.zeros_like(x), y=y, physics=physics)
    assert out.shape == x.shape and out.is_complex() == kwargs.get("complex_primal", False)
    (out - x).abs().square().mean().backward()
    for key, p in net.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0, key


def test_real_back_projections_keep_their_sign():
    """Complex ones become magnitudes; `sr-ct-fourier` returns real ones, because HU are signed."""
    net = build_model("fourier-pdnet", n_iterations=1)
    net.primal_blocks[0].forward = lambda f, image: image  # shows what the block is given
    net.dual_blocks[0].forward = lambda h, projection, g: g.expand_as(h)
    x = torch.rand(1, 1, 16, 16) - 0.5
    real = SimpleNamespace(transform=fftc, backproject=lambda y: ifftc(y).real)
    assert torch.allclose(net(x, y=fftc(x), physics=real), x, atol=1e-5)
    magnitude = SimpleNamespace(transform=fftc, backproject=ifftc)
    assert torch.allclose(net(x, y=fftc(x), physics=magnitude), x.abs(), atol=1e-5)


def test_samples_do_not_influence_each_other():
    """The original "magmax" takes the maximum of the whole batch."""
    torch.manual_seed(0)
    net = randomise(build_model("4")).eval()
    physics = build_physics({"type": "cartesian", "img_size": (16, 16)})
    x = torch.rand(2, 1, 16, 16) * torch.tensor([1.0, 50.0]).view(2, 1, 1, 1)
    y = physics.A(x)
    with torch.no_grad():
        both, alone = net(x, y=y, physics=physics), net(x[:1], y=y[:1], physics=physics)
    assert torch.allclose(both[:1], alone, atol=1e-5)


@pytest.mark.parametrize("y_norm", ["zscore", "magmax"])
def test_blank_measurements_stay_finite(y_norm):
    net = randomise(build_model("pd-net", y_norm=y_norm, init="x0", n_iterations=2)).eval()
    net, x0, y = double(net, torch.rand(1, 1, 8, 8), torch.zeros(1, 1, 7, 5))
    assert net(x0, y=y, physics=Projector((8, 8), (7, 5))).isfinite().all()


def test_masked_uses_the_sampled_operator():
    torch.manual_seed(0)
    mask = torch.rand(16, 16) > 0.5
    physics = build_physics({"type": "cartesian", "img_size": (16, 16), "mask": mask})
    seen = []
    net = build_model("fourier-pdnet", masked=True, init="x0", n_iterations=1)
    net.dual_blocks[0].register_forward_pre_hook(lambda module, args: seen.append(args[1]))
    net(torch.rand(1, 1, 16, 16), y=physics.A(torch.rand(1, 1, 16, 16)), physics=physics)
    assert (seen[0][0, 0][~mask] == 0).all() and (seen[0][0, 0][mask] != 0).all()


@pytest.mark.parametrize("dim,shape,axis", [(2, (13, 9), 3), (3, (5, 6, 7), 3)])
def test_only_the_angles_wrap_around(dim, shape, axis):
    """Rolling the measurements along the angles rolls the output of a dual block; "replicate" does not do that."""
    torch.manual_seed(0)
    rolled = {}
    for padding in ("circular", "replicate"):
        net = build_model("pd-net", dim=dim, n_iterations=1, angular_padding=padding)
        y = torch.rand(1, 7, *shape)
        block = net.dual_blocks[0].layers
        for a in range(2, 2 + dim):
            want, got = block(net._swap(y)), block(net._swap(y.roll(1, a)))
            rolled[padding, a] = torch.allclose(net._swap(want).roll(1, a), net._swap(got), atol=1e-5)
    assert [k for k, same in rolled.items() if same] == [("circular", axis)]


@pytest.mark.parametrize("name,fourier,kwargs", SR[1:3] + SR[4:])
def test_checkpointing_changes_nothing(name, fourier, kwargs):
    """Same output, gradients and batch normalisation statistics."""
    torch.manual_seed(0)
    physics = Downsample((16, 8, 8), fourier)
    x = torch.rand(2, 1, 16, 8, 8)
    plain = randomise(build_model(name, dim=3, **kwargs))
    saving = build_model(name, dim=3, checkpointing=True, **kwargs)
    saving.load_state_dict(plain.state_dict())
    for net in (plain, saving):
        net(x, y=physics.A(x), physics=physics).abs().mean().backward()
    for (key, a), b in zip(plain.named_parameters(), saving.parameters()):
        assert torch.allclose(a.grad, b.grad, atol=1e-6), key
    for (key, a), b in zip(plain.named_buffers(), saving.buffers()):
        assert "num_batches" in key or torch.equal(a, b), key


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="on the CPU, autocast keeps these operations in full precision")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("name", ["33", "111", "55"])
def test_mixed_precision(name, dtype):
    torch.manual_seed(0)
    physics = build_physics({"type": "cartesian", "img_size": (16, 16)}, "cuda")
    x, net = torch.rand(2, 1, 16, 16, device="cuda"), randomise(build_model(name, n_iterations=1)).cuda()
    with torch.autocast("cuda", dtype):
        out = net(x, y=physics.A(x), physics=physics)
    out.mean().backward()
    assert out.dtype == torch.float32 and all(p.grad.isfinite().all() for p in net.parameters())


@pytest.mark.parametrize("kwargs", [{"primal": "resnet"}, {"kernel_size": 4}, {"complex_primal": True}, {"dim": 1}])
def test_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        build_model("pd-net", **kwargs)


def test_bad_inputs():
    net, x, physics = build_model("pd-net"), torch.rand(1, 1, 8, 8), Projector((8, 8), (7, 5))
    with pytest.raises(ValueError, match="one channel"):
        net(x.expand(-1, 2, -1, -1), y=torch.rand(1, 1, 7, 5), physics=physics)
    with pytest.raises(ValueError, match="complex_dual"):
        net(x, y=torch.rand(1, 1, 7, 5, dtype=torch.cfloat), physics=physics)
