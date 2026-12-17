"""The super-resolution models give the original's output from the original's state dict, and keep their contracts."""
import json
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from patternenhancer.Bridge.Registry import build_model

SEED = torch.Generator().manual_seed(0)
WEIGHTS = Path(os.environ.get("PATTERNENHANCER_LEGACY_WEIGHTS", "/nonexistent")) / "FTSRDyn_UNet3D_CHAOS_MT_Centre6p25MaskWoPad"


def same(original, port, x, train=False):
    """Load the original's state dict strictly into the port, then compare outputs (and the aux outputs in training)."""
    port.load_state_dict(original.state_dict(), strict=True)
    original.train(train), port.train(train)
    with torch.no_grad():
        a, b = original(x), port(x)
    return max((u - v).abs().max().item() for u, v in zip(tensors(a), tensors(b), strict=True))


def tensors(output):
    return [t for o in output for t in tensors(o)] if isinstance(output, tuple | list) else [output]


def ddos(legacy):
    legacy("DDoS")
    import models

    return models


def superres(legacy, monkeypatch):
    legacy("superres/training")
    monkeypatch.syspath_prepend(str(Path(sys.path[0]) / "models"))  # SPSR_GG imports its sibling as a top-level module
    import models.RRDB as rrdb
    import models.SPSR_GG as spsr

    return rrdb, spsr


@pytest.mark.parametrize("d,shape,n_levels", [(3, (8, 8, 8), 2), (2, (32, 32), 2), (3, (8, 16, 24), 1)])
def test_shuffleunet(legacy, d, shape, n_levels):
    legacy("NCC1701")
    from Bridge.WarpDrives.ShuffleUNet.net import ShuffleUNet

    kwargs = {"d": d, "num_features": 4, "n_levels": n_levels}
    assert same(ShuffleUNet(**kwargs), build_model("shuffleunet", **kwargs), torch.rand(1, 1, *shape)) < 1e-5


def test_paper_parameter_counts():
    def count(name):
        with torch.device("meta"):  # shapes only: ShuffleUNet has 107 M parameters
            return sum(p.numel() for p in build_model(name).parameters())

    assert count("rrdb") == 246_865
    assert count("spsr") == 493_754
    assert count("unet-mss") == 5_418_563
    assert count("shuffleunet") == 106_957_377


@pytest.mark.parametrize("kwargs", [{}, {"batch_norm": True, "up_mode": "upsample", "dropout": True}, {"depth": 2}])
def test_unet3d(legacy, kwargs):
    models = ddos(legacy)
    small = {"wf": 3, **kwargs}
    assert same(models.UNet(**small), build_model("unet3d", **small), torch.rand(1, 1, 16, 16, 16)) < 1e-5


def test_unet3d_2d_is_the_2d_network():
    net = build_model("unet3d", wf=3, is3D=False).eval()
    assert net(torch.rand(1, 1, 17, 20)).shape == (1, 1, 17, 20)
    assert net.down_path[0].block[0].weight.dim() == 4


@pytest.mark.skipif(not WEIGHTS.is_dir(), reason="published FT weights not found: set PATTERNENHANCER_LEGACY_WEIGHTS")
def test_unet3d_loads_published_weights_strictly():
    from safetensors.torch import load_file

    config = json.loads((WEIGHTS / "config.json").read_text())
    names = "in_channels n_classes depth wf padding batch_norm up_mode dropout".split()
    state = {k.removeprefix("model."): v for k, v in load_file(WEIGHTS / "model.safetensors").items()}
    build_model("unet3d", **{k: config[k] for k in names}).load_state_dict(state, strict=True)


def test_ddos_unet_takes_current_then_prior(legacy):
    models = ddos(legacy)
    original, port = models.UNet(in_channels=2, up_mode="upsample", wf=3), build_model("ddos-unet", wf=3)
    port.load_state_dict(original.state_dict(), strict=True)
    current, prior = torch.rand(1, 1, 16, 16, 16), torch.rand(1, 1, 16, 16, 16)  # the engine's order: [x0, prior]
    with torch.no_grad():
        want = original(torch.cat([prior, current], 1))  # the dataset's order of the original: [prior, current]
        assert (port(torch.cat([current, prior], 1)) - want).abs().max() < 1e-5
        assert (port(torch.cat([prior, current], 1)) - want).abs().max() > 1e-4  # a swap would go unnoticed otherwise


@pytest.mark.parametrize("kwargs", [
    {}, {"mss_up": "trilinear", "mss_interpb4": True}, {"mss_level": 1, "mss_fromlatent": False}, {"depth": 4, "mss_level": 3}])
def test_unet_mss(legacy, kwargs):
    models = ddos(legacy)
    small = {"wf": 2, **kwargs}
    original = models.UNetMSS(**{"mss_up": "nearest", **small})  # the original defaults to trilinear
    port = build_model("unet-mss", **small)
    x = torch.rand(1, 1, 16, 16, 16)
    assert same(original, port, x, train=True) < 1e-5
    assert same(original, port, x, train=False) < 1e-5
    assert port.mss_coeff == pytest.approx(original.mss_coeff)


def test_unet_mss_aux_loss():
    net = build_model("unet-mss", wf=2).train()
    x, target = torch.rand(1, 1, 16, 16, 16), torch.rand(1, 1, 16, 16, 16)
    with torch.no_grad():
        out, aux = net(x)
        loss = net.aux_loss(aux, target, F.l1_loss)
    assert len(aux) == 2 and all(a.shape == out.shape for a in aux) and sum(net.mss_coeff) == pytest.approx(1)
    assert loss == pytest.approx(
        sum(c * F.l1_loss(a, target).item() for c, a in zip(net.mss_coeff, aux)))
    assert isinstance(net.eval()(x), torch.Tensor)


def test_unet_mss_rejects_a_level_that_does_not_fit():
    with pytest.raises(ValueError, match="does not fit"):
        build_model("unet-mss", mss_level=1)  # with the latent output it needs depth - 1 levels, the original crashes


@pytest.mark.parametrize("version,scale", [(1, 2), (1, (2, 1, 1)), (2, (2, 2, 2)), (2, (2, 1, 1)), (3, 2)])
def test_srcnn3d(legacy, version, scale):
    models = ddos(legacy)
    original = [models.SRCNN3D, models.SRCNN3Dv2, models.SRCNN3Dv3][version - 1](scale_factor=scale, num_features=4)
    port = build_model("srcnn3d", scale_factor=scale, num_features=4, version=version)
    x = torch.rand(1, 1, 4, 5, 6)
    port.load_state_dict(original.state_dict(), strict=True)
    original.train(), port.train()
    with torch.no_grad():
        (aux_a, out_a), (out_b, aux_b) = original(x), port(x)  # the original returns (intermediate, final)
    assert max((out_a - out_b).abs().max(), (aux_a - aux_b).abs().max()) < 1e-5
    assert port.aux_loss(aux_b, out_a, F.l1_loss) == pytest.approx(F.l1_loss(aux_a, out_a))


def test_densenet3d(legacy):
    models = ddos(legacy)
    from models import densenet

    kwargs = {"growth_rate": 4, "block_config": (2, 2), "num_init_features": 4}
    original = densenet.DenseNet(n_input_channels=1, num_classes=1, **kwargs)
    assert same(original, build_model("densenet3d", **kwargs), torch.rand(1, 1, 8, 8, 8)) < 1e-5
    assert models.densenet.generate_model(121, n_input_channels=1).model.denseblock3[0] is not None
    assert build_model("densenet3d", depth=121).model.denseblock3.denselayer24 is not None


def test_unet_vseg_and_its_deep_supervision(legacy):
    models = ddos(legacy)
    original, port = models.UNetVSeg(n1=4), build_model("unet-vseg", n1=4)
    x = torch.rand(1, 1, 16, 16, 16)
    port.load_state_dict(original.state_dict(), strict=True)
    x = torch.rand(2, 1, 16, 16, 16)  # batch norm in training mode needs more than one value per channel
    assert same(original, port, x, train=True) < 1e-5  # the original returns [out, d3_out, d4_out]
    with torch.no_grad():
        out, aux = port.train()(x)
        assert [a.shape[2] for a in aux] == [8, 4]
        assert port.aux_loss(aux, out, F.l1_loss).dim() == 0
        assert isinstance(port.eval()(x), torch.Tensor)


@pytest.mark.parametrize("sliceup_first", [False, True])
def test_thisnewnet(legacy, sliceup_first):
    models = ddos(legacy)
    scale = (2, 1, 1)
    kwargs = {"scale_factor": scale, "depth": 2, "num_features": 4, "sliceup_first": sliceup_first}
    original, port = models.ThisNewNet(loss_func=F.l1_loss, **kwargs), build_model("thisnewnet", **kwargs)
    port.load_state_dict(original.state_dict(), strict=True)
    x, target = torch.rand(1, 1, 4, 8, 8), torch.rand(1, 1, 8, 8, 8)
    with torch.no_grad():
        out_a, loss_a = original(x, gt=target)
        out_b, aux = port.train()(x) if not sliceup_first else (port.train()(x), None)
        loss_b = F.l1_loss(out_b, target) + (port.aux_loss(aux, target, F.l1_loss) if aux else 0)
    assert (out_a - out_b).abs().max() < 1e-5 and loss_a == pytest.approx(loss_b.item())
    assert (original.eval()(x) - port.eval()(x)).abs().max() < 1e-5


@pytest.mark.parametrize("kwargs", [{}, {"featureFusion": False}, {"kernel_config": (3, 5, 3, 1)}])
def test_rrdb(legacy, monkeypatch, kwargs):
    original_rrdb, _ = superres(legacy, monkeypatch)
    small = {"nChannels": 1, "nDenseLayers": 2, "nInitFeat": 3, "GrowthRate": 2, **kwargs}
    port = build_model("rrdb", **small)
    x = torch.rand(1, 1, 8, 8, 8)
    if kwargs.get("featureFusion") is False:
        with pytest.raises(RuntimeError):  # the crash that the port fixes: the original's RDBs get the wrong arguments
            original_rrdb.RRDB(**small)(x)
        assert port(x).shape == x.shape
    else:
        assert same(original_rrdb.RRDB(**small), port, x) < 1e-5


def test_multiscale(legacy):
    legacy("superres/training/models")
    from MultiScaleExperiment import MultiScale

    small = {"nChannels": 1, "nDenseLayers": 2, "nInitFeat": 6, "GrowthRate": 3}
    assert same(MultiScale(**small), build_model("multiscale", **small), torch.rand(1, 1, 8, 8, 8)) < 1e-5


def test_spsr(legacy, monkeypatch):
    _, original_spsr = superres(legacy, monkeypatch)
    small = {"nChannels": 1, "nDenseLayers": 2, "nInitFeat": 3, "GrowthRate": 2}
    x, target = torch.rand(1, 1, 8, 8, 8), torch.rand(1, 1, 8, 8, 8)
    original, port = original_spsr.SPSR_GG(**small), build_model("spsr", **small)
    assert same(original, port, x, train=True) < 1e-5  # (out, edge_out)
    assert same(original, port, x, train=False) < 1e-5
    with torch.no_grad():
        _, edge = port.train()(x)
        assert port.aux_loss(edge, target, F.l1_loss) == pytest.approx(
            F.l1_loss(edge, original_spsr._generate_edges(target)).item(), abs=1e-6)


def test_beyondnyquist_unet(legacy):
    legacy("superres/training/models")
    from UNetModel import Unet

    assert same(Unet(1, 1, 2), build_model("beyondnyquist-unet", filters=2), torch.rand(1, 1, 32, 32, 32)) < 1e-5


def test_beyondnyquist_densenet(legacy):
    legacy("superres/training/models")
    from DenseNetModel import DenseNet

    kwargs = {"growth_rate": 3, "block_config": (2, 2), "num_init_features": 4}
    assert same(DenseNet(**kwargs), build_model("beyondnyquist-densenet", **kwargs), torch.rand(1, 1, 8, 8, 8)) < 1e-5
