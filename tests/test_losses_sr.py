"""Perceptual, mixed gradient and legacy SSIM3D losses against the originals."""
import pytest
import scipy.ndimage
import torch
import torch.nn.functional as F

from patternenhancer.Engineering.losses import build_loss
from patternenhancer.Engineering.losses.gradient import sobel_edges


def save_backbone(net, path):
    torch.save({"state_dict": net.state_dict()}, path)
    return str(path)


def test_perceptual_unet3d_equals_original(legacy, monkeypatch, tmp_path):
    legacy("DDoS")
    legacy("NCC1701")
    from Engineering.pLoss import perceptual_loss
    from models import UNetVSeg

    net = UNetVSeg(n1=4)
    path = save_backbone(net, tmp_path / "vseg.pth")
    monkeypatch.setattr(perceptual_loss, "U_Net_DeepSup", lambda: UNetVSeg(n1=4))  # the original's width is fixed to 64
    monkeypatch.setattr(torch, "load", lambda *a, **k: {"state_dict": net.state_dict()})
    original = perceptual_loss.PerceptualLoss(device="cpu", loss_model="unet3Dds", n_level=3)
    monkeypatch.undo()
    port = build_loss({"type": "perceptual", "loss_model": "unet3Dds", "weights": path, "n1": 4, "n_level": 3})
    a, b = torch.rand(2, 1, 16, 16, 16), torch.rand(2, 1, 16, 16, 16)
    assert abs(original(a, b).item() - port(a, b).item()) < 1e-5


def test_perceptual_unet2d_equals_original(legacy, monkeypatch, tmp_path):
    legacy("NCC1701")
    from Engineering.pLoss import perceptual_loss
    from Engineering.pLoss.simpleunet import UNet

    def small(**kwargs):
        return UNet(**{**kwargs, "wf": 2})  # the original's width is fixed to 64

    net = small(in_channels=1, out_channels=1, depth=5, padding=True, batch_norm=False, up_mode="upsample", is3D=False)
    path = save_backbone(net, tmp_path / "unet2d.pth")
    monkeypatch.setattr(perceptual_loss, "UNet", small)
    monkeypatch.setattr(torch, "load", lambda *a, **k: {"state_dict": net.state_dict()})
    original = perceptual_loss.PerceptualLoss(device="cpu", loss_model="unet2D", n_level=4)
    monkeypatch.undo()
    port = build_loss({"type": "perceptual", "loss_model": "unet2D", "weights": path, "n1": 4, "n_level": 4})
    a, b = torch.rand(2, 1, 32, 32), torch.rand(2, 1, 32, 32)
    assert abs(original(a, b).item() - port(a, b).item()) < 1e-5


@pytest.mark.slow
@pytest.mark.parametrize("loss_model", ["resnext1012D", "densenet161"])
def test_perceptual_torchvision_backbones(loss_model, tmp_path, legacy, monkeypatch):
    import torchvision

    ctor = {"resnext1012D": torchvision.models.resnext101_32x8d, "densenet161": torchvision.models.densenet161}[loss_model]
    net = ctor()
    first = "conv1" if loss_model == "resnext1012D" else "features.conv0"
    parent = net.get_submodule(first.rpartition(".")[0]) if "." in first else net
    old = getattr(parent, first.rpartition(".")[2])
    setattr(parent, first.rpartition(".")[2], torch.nn.Conv2d(1, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False))
    head = "fc" if loss_model == "resnext1012D" else "classifier"
    setattr(net, head, torch.nn.Linear(getattr(net, head).in_features, 33))
    path = tmp_path / "backbone.pth"
    torch.save(net.state_dict(), path)  # the torchvision backbones are saved as plain state dicts
    loss = build_loss({"type": "perceptual", "loss_model": loss_model, "weights": str(path), "n_level": 5})
    if loss_model == "resnext1012D":
        legacy("NCC1701")
        from Engineering.pLoss import perceptual_loss

        monkeypatch.setattr(torch, "load", lambda *a, **k: net.state_dict())
        original = perceptual_loss.PerceptualLoss(device="cpu", loss_model="resnext1012D", n_level=5)
        monkeypatch.undo()
    a, b = torch.rand(1, 1, 64, 64), torch.rand(1, 1, 64, 64)
    value = loss.eval()(a, b)
    assert value > 0
    if loss_model == "resnext1012D":
        assert abs(original(a, b).item() - value.item()) < 1e-4 * value.item()


def test_perceptual_backbone_is_frozen_but_the_input_gets_gradients(tmp_path):
    from patternenhancer.Bridge.WarpDrives.DDoS.VSeg import UNetVSeg

    path = save_backbone(UNetVSeg(n1=4), tmp_path / "vseg.pth")
    loss = build_loss({"type": "perceptual", "weights": path, "n1": 4})
    assert not any(p.requires_grad for p in loss.parameters())
    before = {k: v.clone() for k, v in loss.state_dict().items()}
    loss.train()  # as Lightning does at the start of fit: the batch norms must stay in evaluation mode
    assert not any(m.training for m in loss.blocks.modules())
    out = torch.rand(2, 1, 16, 16, 16, requires_grad=True)
    loss(out, torch.rand(2, 1, 16, 16, 16)).backward()
    assert out.grad.abs().sum() > 0
    assert all(torch.equal(v, loss.state_dict()[k]) for k, v in before.items())


def test_perceptual_needs_weights_and_never_downloads():
    with pytest.raises(ValueError, match="needs `weights`"):
        build_loss({"type": "perceptual", "loss_model": "unet3Dds"})
    for name in ("resnext1012D", "densenet161"):
        with pytest.raises(ValueError, match="exactly one of"):
            build_loss({"type": "perceptual", "loss_model": name})


def test_sobel_edges_2d_equals_scipy():
    x = torch.rand(1, 2, 12, 14)
    got = sobel_edges(x)
    want = [0.5 * torch.from_numpy(scipy.ndimage.sobel(c.numpy(), axis=0, mode="constant")) for c in x[0]]
    want_x = [0.5 * torch.from_numpy(scipy.ndimage.sobel(c.numpy(), axis=1, mode="constant")) for c in x[0]]
    assert torch.allclose(got[0], torch.stack([torch.hypot(a, b) for a, b in zip(want, want_x)]), atol=1e-5)


def test_mixed_gradient_3d_equals_original_edges(legacy):
    legacy("superres/training/losses")
    from mixed_gradient_loss import _custom_sobel, _generate_edges

    a, b = torch.rand(1, 1, 8, 9, 10), torch.rand(1, 1, 8, 9, 10)
    filters = [_custom_sobel([3, 3, 3], axis=i).float() for i in range(3)]
    edges_a, edges_b = _generate_edges(a, *filters), _generate_edges(b, *filters)
    assert (sobel_edges(a) - edges_a).abs().max() < 1e-5
    loss = build_loss({"type": "mixed-gradient", "lam": 0.3})
    assert loss(a, b).item() == pytest.approx(F.mse_loss(a, b).item() + 0.3 * F.mse_loss(edges_a, edges_b).item(), abs=1e-6)


def test_mixed_gradient_sees_edges_and_works_in_2d():
    flat, step = torch.zeros(1, 1, 16, 16), torch.zeros(1, 1, 16, 16)
    step[..., 8:] = 1
    close = flat + 0.01 * torch.rand(1, 1, 16, 16)
    loss = build_loss({"type": "mixed-gradient", "lam": 1.0})
    only_edges = build_loss({"type": "mixed-gradient", "lam": 0.0})
    assert loss(step, flat) > only_edges(step, flat) > 0 and loss(close, flat) < loss(step, flat)


def test_ssim3d_legacy_equals_superres_and_differs_from_msssim(legacy):
    legacy("superres/training/losses")
    from pytorch_ssim import SSIM3D

    a, b = torch.rand(2, 1, 16, 16, 16), torch.rand(2, 1, 16, 16, 16)
    legacy_loss = build_loss("ssim3d-legacy")
    assert abs(legacy_loss(a, b).item() - (1 - SSIM3D(window_size=11)(a, b).item())) < 1e-5
    assert abs(legacy_loss(a, a).item()) < 1e-5
    assert abs(build_loss({"type": "ssim", "dim": 3})(a, b).item() - legacy_loss(a, b).item()) > 1e-3  # padding differs


def test_gradient_of_flat_images_is_finite():
    target, weight = torch.zeros(1, 1, 16, 16), torch.ones(1, requires_grad=True)
    target[..., 6:10, 6:10] = 1  # everything around it is flat
    build_loss("mixed-gradient")(0.9 * weight * target, target).backward()
    assert weight.grad.isfinite().all() and weight.grad < 0
