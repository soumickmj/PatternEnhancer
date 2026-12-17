import sys
from types import SimpleNamespace

import pytest
import torch

from patternenhancer.Bridge.Registry import build_model, get_arch
from patternenhancer.Bridge.WarpDrives.ReconResNet.KSPReconResNet import KSPResNet
from patternenhancer.Engineering.physics.base import build_physics
from patternenhancer.Engineering.physics.fft import fftc, ifftc

SMALL = {"res_blocks": 2, "starting_nfeatures": 2, "res_drop_prob": 0.0}
l1 = torch.nn.functional.l1_loss


@pytest.fixture
def original(legacy, monkeypatch):
    legacy("NCC1701")
    # only its weight initialisation is used, which the copied state dict replaces; the real module needs
    # `async_timeout` and a dozen packages
    monkeypatch.setitem(sys.modules, "Engineering.utilities", SimpleNamespace(CustomInitialiseWeights=lambda m: None))

    def load(module):
        return __import__(f"Bridge.WarpDrives.ReconResNet.{module}", fromlist=["x"])

    return load


def batch(*size, seed=0, channels=1):
    """Two samples of different brightness: shows whether a maximum is taken per sample or per batch."""
    x = torch.rand(2, channels, *size, generator=torch.Generator().manual_seed(seed))
    return x * torch.tensor([1.0, 0.3]).view(2, *[1] * (x.ndim - 1))


def same(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert (a - b).abs().max() < 1e-5


@pytest.mark.parametrize("kwargs", [
    {}, {"complex_weights": False}, {"is_relu_leaky": False}, {"inner_norm_ksp": False}, {"n_channels": 2},
    {"updown_blocks": 2}, {"updown_blocks": 2, "complex_weights": False, "do_batchnorm": True},
    {"updown_blocks": 2, "upinterp_algo": "bilinear"}, {"updown_blocks": 2, "upinterp_algo": "convtrans"},
    {"updown_blocks": 2, "upinterp_algo": "convtrans", "post_interp_convtrans": True},
    {"updown_blocks": 1, "is3D": True}, {"updown_blocks": 1, "is3D": True, "upinterp_algo": "convtrans"},
    {"img_out_mode": 1}, {"img_out_mode": 2, "do_batchnorm": True}, {"under_replace": True},
    *({"out_act": a} for a in ("sigmoid", "tanh", "")), *({"forwardV": v, "updown_blocks": 2} for v in range(1, 6))],
    ids=str)
def test_ksp_equals_original(original, kwargs):
    odd = kwargs.get("upinterp_algo") != "convtrans" or kwargs.get("post_interp_convtrans")
    size = (*([8] if kwargs.get("is3D") else []), *((35, 30) if odd else (32, 36)))
    kwargs = {**SMALL, **kwargs}
    mask = (torch.rand(size) > 0.5).float() if kwargs.get("under_replace") else None
    old = original("KSPReconResNet").ResNet(under_mask=mask, **kwargs).eval()
    new = KSPResNet(**kwargs, legacy_norm=True).eval()
    new.load_state_dict(old.state_dict())
    ksp = fftc(batch(*size, channels=kwargs.get("n_channels", 1)) + 0j)
    with torch.no_grad():
        same(old(ksp), new(ksp, mask))


@pytest.mark.parametrize("kwargs", [
    *({"connect_mode": m} for m in ("serial", "parallel", "w_parallel")),
    {"upinterp_algo": "sinc"}, {"do_batchnorm": True, "connect_mode": "serial"}, {"inner_norm_ksp": False},
    {"is3D": True, "updown_blocks": 1}, {"in_channels": 2, "connect_mode": "serial"}, {"forwardV": 5}], ids=str)
def test_dualspace_equals_original(original, kwargs):
    kwargs = {**SMALL, **kwargs}
    old = original("DualSpaceReconResNet").DualSpaceResNet(**kwargs).eval()
    new = build_model("2", **kwargs, legacy_norm=True, complex_norm="none").eval()
    new.load_state_dict(old.state_dict())
    x = batch(*([8] if kwargs.get("is3D") else []), 32, 36, channels=kwargs.get("in_channels", 1))
    with torch.no_grad():
        same(old(x), new(x))


@pytest.mark.parametrize("model_id,kwargs", [
    ("8", {}), ("9", {}), ("8", {"upinterp_algo": "sinc"}), ("9", {"upinterp_algo": "sinc"}),
    ("9", {"out_act": "relu", "inner_norm_ksp": False}), ("8", {"is3D": True, "updown_blocks": 1}),
    ("9", {"is3D": True, "updown_blocks": 1}), ("10", {}), ("10", {"complex_moconet": True})], ids=str)
def test_moco_equals_original(original, model_id, kwargs):
    """Image and training loss; with the engine's loss on the image for MoCoReCo only, as in the original."""
    kwargs = {**SMALL, **get_arch(model_id)[1], **kwargs}
    torch.manual_seed(0)
    module, name = {"10": ("MoCoReCo", "MoCoReCoNet")}.get(model_id, ("CentreKSPMoCoNet", "CentreKSPMoCoNet"))
    old = getattr(original(module), name)(**kwargs)
    if kwargs.get("complex_moconet"):  # 56 blocks without normalisation overflow the complex tanh at initialisation
        for p in old.parameters():
            p.data *= 0.2
    new = build_model(model_id, **kwargs, legacy_norm=True)
    new.load_state_dict(old.state_dict())
    size = (4, 256, 256) if kwargs.get("is3D") else (256, 256)
    x, truth = batch(*size), batch(*size, seed=1)
    with torch.no_grad():
        want, want_loss = old(x, truth, l1)
        got, aux = new(x)
        loss = new.aux_loss(aux, truth, l1) + (l1(got, truth) if model_id == "10" else 0)
        same(want, got)
        assert abs(want_loss - loss) < 1e-5
        same(want, new.eval()(x))


@pytest.mark.parametrize("name,kwargs", [
    ("ksp-reconresnet", {}), ("dualspace-resnet", {}), ("centre-ksp-moco", {}),
    ("centre-ksp-moco", {"complex_moconet": True}), ("moco-reco", {})], ids=str)
def test_samples_do_not_influence_each_other(name, kwargs):
    torch.manual_seed(0)
    x = torch.cat([batch(48, 40), torch.zeros(1, 1, 48, 40)])  # an empty slice must not give NaN either
    net, old = (build_model(name, **SMALL, **kwargs, legacy_norm=flag).eval() for flag in (False, True))
    old.load_state_dict(net.state_dict())
    with torch.no_grad():
        together, alone = net(x), net(x[1:2])
        assert together.isfinite().all()
        assert torch.allclose(together[1:2], alone, atol=5e-5)
        assert (old(x)[1:2] - old(x[1:2])).abs().max() > 5e-4  # the dark sample under the bright one's maximum


def test_truth_is_normalised_by_its_own_maximum():
    net = build_model("centre-ksp-moco", **SMALL)
    out, aux = net(batch(48, 40))
    truth = batch(48, 40, seed=1)
    loss = net.aux_loss(aux, truth, l1)
    assert torch.allclose(loss, net.aux_loss(aux, truth * torch.tensor([5.0, 0.1]).view(2, 1, 1, 1), l1))
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


def test_initialisation():
    net = build_model("dualspace-resnet", res_blocks=1, starting_nfeatures=32, do_batchnorm=True)
    real, whole = net.imnet.resblocks[0].conv_block, net.kspnet.resblocks[0].conv_block
    assert 0.019 < real[1].weight.std() < 0.021
    assert 0.9 < real[2].weight.mean() < 1.1 and real[2].weight.std() > 0
    fans = 9 * (32 + 32)
    assert 0.95 < whole[0].weight.abs().square().mean() * fans / 2 < 1.05  # Rayleigh with sigma^2 = 1 / (fan_in + fan_out)
    assert torch.equal(whole[1].weight[:, :, 0], torch.eye(2))


def test_crop():
    x = batch(50, 70)
    assert build_model("8", **SMALL).eval()(x).shape == x.shape  # 12 x 17 is rounded up to 12 x 20
    assert build_model("8", **SMALL, crop=16).eval()(x).shape == x.shape
    with pytest.raises(ValueError, match="divisible by 4"):
        build_model("8", **SMALL, crop=(18, 16)).eval()(x)
    assert build_model("8", **SMALL, crop=(18, 16), post_interp_convtrans=True).eval()(x).shape == x.shape


@pytest.mark.parametrize("name,size", [("cartesian", (16, 18)), ("cartesian3d", (8, 16, 18))])
def test_ksp_reconresnet_works_on_the_measurements(name, size):
    mask = (torch.rand(2, 1, *size) > 0.5).float()
    physics = build_physics({"type": name, "img_size": size})
    physics.update(mask=mask)
    x = torch.randn(2, 1, *size, dtype=torch.cfloat)
    y = physics.A(x)
    net = build_model("1", **SMALL, is3D=len(size) == 3, under_replace=True, img_out_mode=1).eval()
    out = net(physics.init(y), y=y, physics=physics)
    assert torch.allclose(mask * physics.transform(out), y, atol=1e-5)  # the measured samples survive
    net.img_out_mode = 2
    assert torch.allclose(net(physics.init(y).abs(), y=y, physics=physics), out.abs())  # x0 is not used


def test_ksp_reconresnet_without_measurements():
    net = build_model("1", **SMALL).eval()
    x0 = torch.randn(1, 1, 16, 18, dtype=torch.cfloat)
    assert torch.allclose(net(x0), ifftc(net.restore(fftc(x0))).abs())


@pytest.mark.parametrize("name,task", [("ksp-reconresnet", "recon"), ("dualspace-resnet", "recon"),
                                       ("centre-ksp-moco", "moco"), ("moco-reco", "moco")])
def test_one_engine_step(name, task):
    from patternenhancer.Bridge.AuxiliaryEngines.ReconEngine import ReconEngine

    torch.manual_seed(0)
    task = {"pattern": {"type": "motion"}} if task == "moco" else {"physics": {"type": "cartesian", "img_size": (32, 32)}}
    engine = ReconEngine(name, dict(SMALL), **task)
    loss = engine.training_step({"x": batch(32, 32), "meta": {"seed": [1, 2]}}, 0)
    loss.backward()
    assert loss.isfinite()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in engine.net.parameters())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("model_id", ["1", "2", "8", "9", "10"])
def test_mixed_precision(model_id, dtype):
    net = build_model(model_id, **SMALL).cuda()
    with torch.autocast("cuda", dtype):
        out = net(batch(44, 36).cuda())
    out = out[0] if isinstance(out, tuple) else out
    assert out.isfinite().all()
    out.float().sum().backward()


def test_complex_instance_norm():
    """"instance" gives uncorrelated parts of variance 1 for each sample and channel; "rms" keeps a global phase."""
    from patternenhancer.Bridge.WarpDrives.ReconResNet.KSPReconResNet import ComplexInstanceNorm

    g = torch.Generator().manual_seed(0)
    noise = torch.randn(2, 2, 3, 40, 50, generator=g)
    x = torch.complex(3 * noise[0] + 5, noise[0] + 0.5 * noise[1]) * 1e3  # correlated, off centre, large
    y = ComplexInstanceNorm("instance")(x)
    for part in (y.real.square(), y.imag.square()):
        assert torch.allclose(part.mean((2, 3)), torch.ones(2, 3), atol=1e-3)
    assert (y.real * y.imag).mean((2, 3)).abs().max() < 1e-3 and y.mean((2, 3)).abs().max() < 1e-3
    rms, turn = ComplexInstanceNorm("rms"), torch.exp(torch.tensor(1j))
    assert torch.allclose(rms(x).abs().square().mean((2, 3)), torch.ones(2, 3), atol=1e-4)
    assert torch.allclose(rms(x * turn), rms(x) * turn, atol=1e-4)
    assert all(ComplexInstanceNorm(m)(torch.zeros(1, 1, 8, 8, dtype=torch.cfloat)).isfinite().all() for m in ("instance", "rms"))


def test_dualspace_has_the_missing_normalisation_by_default():
    """The original's nn.Identity there ends in NaN after 18 to 58 steps at full size (docs/complex-normalisation.md)."""
    assert build_model("2", **SMALL).kspnet.resblocks[0].conv_block[1].mode == "rms"
    assert isinstance(build_model("2", **SMALL, complex_norm="none").kspnet.resblocks[0].conv_block[1], torch.nn.Identity)
