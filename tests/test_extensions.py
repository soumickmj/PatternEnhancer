"""Uncertainty, explainability (Captum) and the diffusion-prior interface, on phantoms and tiny networks, on the CPU."""
import nibabel as nib
import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

from patternenhancer.Bridge import cli
from patternenhancer.Bridge.AuxiliaryEngines.Inference import reconstruct_patches, reconstruct_slices
from patternenhancer.Bridge.AuxiliaryEngines.ReconEngine import ReconEngine
from patternenhancer.Bridge.AuxiliaryEngines.Uncertainty import Uncertain, uncertainty
from patternenhancer.Bridge.Registry import Setting, WeightCard, build_model, get_arch, save_weight
from patternenhancer.Engineering.datasets import build_dataset
from patternenhancer.Engineering.physics.base import build_physics, to_channels
from patternenhancer.TenForward import explain as explain_module

SIZE = [16, 16]


def phantom(n=2, size=SIZE):
    return default_collate([build_dataset({"type": "phantom", "size": size, "length": n})[i] for i in range(n)])["x"]


def engine(drop=0.5, **kwargs):
    torch.manual_seed(0)
    e = ReconEngine("reconresnet", {"res_blocks": 1, "starting_nfeatures": 4, "res_drop_prob": drop}, norm="input", **kwargs)
    with torch.no_grad():  # an untrained network is nearly constant: give the weights some size
        for p in e.net.parameters():
            p.add_(0.2 * torch.randn_like(p))
    return e.eval()


def run(e, x0):
    return e.reconstruct({"x0": x0, "y": None})


@pytest.mark.parametrize("method", ["mc-dropout", "weight-noise", "tta"])
def test_uncertainty_seeded_and_clean(method):
    e, x0 = engine(), phantom()
    before = {k: v.clone() for k, v in e.net.state_dict().items()}
    torch.manual_seed(5)
    state = torch.get_rng_state()
    mean, std = uncertainty(e, {"x0": x0, "y": None}, method, samples=4, seed=1)
    assert torch.equal(torch.get_rng_state(), state), "the global generator must be left alone"
    assert all(torch.equal(before[k], v) for k, v in e.net.state_dict().items()), "weights restored"
    assert not any(m.training for m in e.net.modules()), "back in eval mode"
    assert mean.shape == x0.shape and std.shape == x0.shape and std.max() > 0
    again = uncertainty(e, {"x0": x0, "y": None}, method, samples=4, seed=1)
    assert torch.equal(again[0], mean) and torch.equal(again[1], std)
    if method != "tta":
        assert not torch.equal(uncertainty(e, {"x0": x0, "y": None}, method, samples=4, seed=2)[1], std)


def test_mc_dropout_only_switches_dropout_and_needs_it():
    e, x0 = engine(), phantom()
    plain = engine()
    plain.net = torch.nn.Conv2d(1, 1, 3, padding=1)
    with pytest.raises(ValueError, match="no dropout"):
        uncertainty(plain, {"x0": x0}, "mc-dropout")
    plain.net = torch.nn.Sequential(torch.nn.Conv2d(1, 1, 3, padding=1), torch.nn.Dropout2d(0.0))
    with pytest.raises(ValueError, match="above 0"):  # else the map says "no uncertainty"
        uncertainty(plain, {"x0": x0}, "mc-dropout")
    seen = []
    original = e.net.forward
    e.net.forward = lambda x: (seen.append({type(m).__name__ for m in e.net.modules() if m.training}), original(x))[1]
    uncertainty(e, {"x0": x0, "y": None}, "mc-dropout", samples=2)
    assert seen and all(s == {"Dropout2d"} for s in seen)


def test_tta_refuses_measurements_and_matches_identity_for_equivariant_net():
    physics = {"type": "cartesian", "img_size": SIZE}
    e = ReconEngine("reconresnet", {"res_blocks": 1, "starting_nfeatures": 4}, physics=physics,
                    pattern={"type": "equispaced", "accel": 2}).eval()
    with pytest.raises(ValueError, match="measurements"):
        uncertainty(e, {"x0": phantom(), "y": phantom()}, "tta")
    seen = []
    e.net = torch.nn.Module()
    e.net.forward = lambda x: seen.append(x) or x
    uncertainty(e, {"x0": phantom(), "y": None}, "tta")
    assert len(seen) == 4 and not any(torch.allclose(x, seen[0].rot90(1, (-2, -1))) for x in seen), "artefacts keep their axis"
    # a pointwise network commutes with every flip and rotation: no variation. A bug in the inverse would show as std > 0
    e = engine()
    e.net = torch.nn.Conv2d(1, 1, 1)
    mean, std = uncertainty(e, {"x0": phantom(), "y": None}, "tta", samples=8)
    assert std.max() < 1e-5 and torch.allclose(mean, run(e, phantom()), atol=1e-5)
    with pytest.raises(ValueError, match="at least two"):
        uncertainty(e, {"x0": phantom()}, "tta", samples=1)


def test_ensemble_is_the_spread_of_the_members():
    x0 = phantom()
    a, b = engine(), engine()
    with torch.no_grad():
        for p in b.net.parameters():
            p.add_(0.3 * torch.randn_like(p))
    mean, std = uncertainty(a, {"x0": x0, "y": None}, "ensemble", members=[b])
    outs = torch.stack([run(a, x0), run(b, x0)])
    assert torch.allclose(mean, outs.mean(0), atol=1e-6) and torch.allclose(std, outs.std(0), atol=1e-6)
    with pytest.raises(ValueError, match="members"):
        uncertainty(a, {"x0": x0}, "ensemble")


def test_uncertain_works_with_the_inference_functions():
    e = engine()
    volume = phantom(3)[:, 0]
    wrapped = Uncertain(e, "mc-dropout", samples=3, seed=0)
    mean = reconstruct_slices(wrapped, volume, batch_size=2)
    std = reconstruct_slices(wrapped.replay(), volume, batch_size=2)
    assert mean.shape == std.shape == volume.shape and std.max() > 0 and not torch.equal(mean, std)
    assert torch.equal(mean, reconstruct_slices(Uncertain(e, "mc-dropout", samples=3, seed=0), volume, batch_size=2))
    # 3D patches, blended: the same call, the std blended in the same way
    net3 = ReconEngine("reconresnet", {"res_blocks": 1, "starting_nfeatures": 4, "is3D": True, "res_drop_prob": 0.5}).eval()
    w3 = Uncertain(net3, "weight-noise", samples=2)
    cube = torch.rand(8, 8, 8)
    mean3 = reconstruct_patches(w3, cube, (8, 8, 8))
    assert reconstruct_patches(w3.replay(), cube, (8, 8, 8)).shape == mean3.shape == cube.shape


def test_explain_maps_match_the_gradient_and_roi():
    e = engine(drop=0.0)
    x0 = phantom(1)
    box = (4, 12, 4, 12)
    for method in explain_module.METHODS:
        amap = explain_module.explain(e, x0, method, box, window=4)
        assert amap.shape == x0.shape and amap.abs().max() > 0
    # for a linear map the integrated gradient is the gradient times the input: attribution outside the receptive field of the
    # ROI is zero for a 1x1 convolution
    e.net, e.norm.mode = torch.nn.Conv2d(1, 1, 1), "none"  # the peak of x0 would carry gradient to its own pixel
    amap = explain_module.explain(e, x0, "saliency", box)
    assert amap[..., :4, :].abs().max() == 0 and amap[..., box[0]:box[1], box[2]:box[3]].abs().min() > 0
    ig = explain_module.explain(e, x0, "integrated-gradients", box)
    target = run(e, x0)[..., 4:12, 4:12].mean() - run(e, torch.zeros_like(x0))[..., 4:12, 4:12].mean()
    assert torch.allclose(ig.sum(), target, atol=1e-4), "completeness of integrated gradients"
    with pytest.raises(ValueError, match="not the measurements"):
        explain_module.explain(ReconEngine("pd-net", physics={"type": "ct-parallel", "img_size": SIZE, "n_angles": 8, "n_detectors": 48}),
                               x0)


def test_explain_command_writes_nifti_and_png(tmp_path, monkeypatch):
    e = engine(drop=0.0)
    card = WeightCard("reconresnet/test", "reconresnet", Setting(modality="mri", task="recon", dim="2d"))
    save_weight(tmp_path / "w", e.net.state_dict(), dict(e.hparams), card)
    volume = phantom(3, [16, 16])[:, 0].numpy()
    nib.save(nib.Nifti1Image(np.moveaxis(volume, 0, 2), np.eye(4)), tmp_path / "in.nii.gz")
    monkeypatch.setattr("sys.argv", ["patternenhancer"])
    cli.main(["explain", "--weight", str(tmp_path / "w"), "--input", str(tmp_path / "in.nii.gz"), "--slice", "1",
              "--method", "saliency", "--target", "4", "12", "4", "12", "--output", str(tmp_path / "map.nii.gz"),
              "--png", str(tmp_path / "map.png"), "--device", "cpu"])
    out = np.moveaxis(nib.load(tmp_path / "map.nii.gz").get_fdata(), 2, 0)
    assert out.shape == volume.shape and out[1].any() and not out[0].any() and not out[2].any()
    assert (tmp_path / "map.png").stat().st_size > 0


# ----- diffusion prior


def smoothing_denoiser(x, sigma):
    """An analytic denoiser: a box filter whose weight grows with the noise level."""
    blur = torch.nn.functional.avg_pool2d(torch.nn.functional.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
    w = float(sigma) / (float(sigma) + 0.05)
    return w * blur + (1 - w) * x


class Smooth(torch.nn.Module):
    forward = staticmethod(smoothing_denoiser)


def diffusion_setup(seed=0, iterations=8):
    net = build_model("diffusion-diffpir", iterations=iterations, sigma=0.01, seed=seed)
    net.denoiser = Smooth()
    net.loaded.fill_(True)
    physics = build_physics({"type": "cartesian", "img_size": SIZE})
    x = phantom(1)
    mask = torch.zeros(1, 1, *SIZE)
    mask[..., ::2, :] = 1
    mask[..., 6:10, :] = 1
    physics.update(mask=mask)
    y = physics.A(x.to(torch.cfloat))
    start = to_channels(torch.full_like(x, 0.5).to(torch.cfloat))  # a grey image that does not know the measurements
    return net, physics, x, y, start


def test_diffusion_registered_needs_weights_and_physics():
    arch, _ = get_arch("diffusion-diffpir")
    assert arch.capability.needs_physics
    net = build_model("diffusion-diffpir")
    _, physics, _, y, start = diffusion_setup()
    with pytest.raises(RuntimeError, match="no weights"):
        net(start, y=y, physics=physics)


def test_diffusion_sampler_runs_seeded_and_respects_measurements():
    net, physics, x, y, start = diffusion_setup()
    state = torch.get_rng_state()
    out = net(start, y=y, physics=physics)
    assert torch.equal(torch.get_rng_state(), state)
    assert out.shape == start.shape and torch.isfinite(out).all()
    again = net(start, y=y, physics=physics)
    assert torch.equal(out, again)
    other, *_ = diffusion_setup(seed=1)
    assert not torch.equal(other(start, y=y, physics=physics), out)

    def misfit(image):
        return (physics.A(torch.complex(*image.chunk(2, 1))) - y).abs().norm()

    assert misfit(out) < 0.5 * misfit(start)
    # the data fidelity does the work: without its step (a prior alone) the measurements are not met
    net.settings["lambda_"] = 1e6  # rho grows with lambda_: the data step vanishes
    assert misfit(net(start, y=y, physics=physics)) > 2 * misfit(out)


def test_diffusion_in_the_engine():
    e = ReconEngine("diffusion-diffpir", {"iterations": 4}, physics={"type": "cartesian", "img_size": SIZE},
                    pattern={"type": "equispaced", "accel": 2}, representation="channels", norm="none")
    e.net.denoiser = Smooth()
    e.net.loaded.fill_(True)
    out = e.eval().reconstruct({"x": phantom(2), "meta": {"seed": [0, 1]}})
    assert out.is_complex() and out.shape == (2, 1, *SIZE)
