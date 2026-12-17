"""`patternenhancer infer` on raw data, 3D samples and dynamic series."""
import numpy as np
import pytest
import torch

from patternenhancer.Bridge.AuxiliaryEngines.Inference import (
    reconstruct_dynamic,
    reconstruct_measurements,
    resize_volume,
)
from patternenhancer.Bridge.AuxiliaryEngines.ReconEngine import ReconEngine
from patternenhancer.Engineering.datasets.io import Volume
from patternenhancer.Engineering.datasets.phantom import Phantom

RESNET = {"res_blocks": 1, "starting_nfeatures": 4}


class Echo(torch.nn.Module):
    def forward(self, x0, **_):
        return x0[:, :1]


def engine(echo=True, **kwargs):
    e = ReconEngine("reconresnet", RESNET, norm="none", **kwargs).eval()
    if echo:
        e.net = Echo()
    return e


def truth(size, n):
    data = Phantom(size, n)
    return torch.stack([data[i]["x"] for i in range(n)])


@pytest.mark.parametrize("stacked", [True, False])
def test_single_coil_kspace_with_a_mask_per_file_or_per_slice(stacked):
    e = engine(physics={"type": "cartesian", "img_size": (32, 32)})
    x, mask = truth((32, 32), 5), (torch.rand(32, 1) > 0.3).expand(32, 32)
    e.physics.update(mask=mask[None, None].float())
    y = e.physics.A(x)
    extra = {"y": y, "mask": mask.float().expand(5, 1, 32, 32) if stacked else mask}
    out = reconstruct_measurements(e, Volume(x[:, 0], extra=extra, meta={"slices_first": stacked}), batch_size=2)
    assert torch.allclose(out, e.physics.init(y).abs()[:, 0], atol=1e-6)


def test_multicoil_kspace_gets_its_coil_maps_from_the_data():
    from patternenhancer.Engineering.physics.multicoil import simulate_coil_maps

    e = engine(physics={"type": "multicoil", "img_size": (48, 48)})
    x = truth((48, 48), 2)
    e.physics.update(mask=torch.ones(1, 1, 48, 48), coil_maps=simulate_coil_maps((48, 48), coils=4, seed=0)[None])
    volume = Volume(x[:, 0], extra={"y": e.physics.A(x)}, meta={})
    e.physics.update(coil_maps=torch.zeros(1, 4, 48, 48, dtype=torch.cfloat))
    out = reconstruct_measurements(e, volume)
    inside = x[:, 0] > 0.1
    assert ((out - x[:, 0])[inside].abs() / x[:, 0][inside]).mean() < 0.05


def test_a_3d_sample():
    e = engine(physics={"type": "cartesian3d", "img_size": (8, 16, 16)})
    x = truth((8, 16, 16), 1)
    out = reconstruct_measurements(e, Volume(x[0, 0], extra={"y": e.physics.A(x)[0]}))
    assert torch.allclose(out, x[0, 0], atol=1e-5)


def test_dynamic_feeds_each_result_to_the_next_time_point():
    seen = []

    class Spy(torch.nn.Module):
        def forward(self, x):
            seen.append(x[0, 1].clone())
            return x[:, :1] + 1

    e = ReconEngine("ddos-unet", {"wf": 2}, norm="none").eval()
    e.net = Spy()
    series = torch.rand(3, 4, 8, 8)
    with pytest.raises(ValueError, match="static"):
        reconstruct_dynamic(e, series, None, (4, 8, 8))
    out = reconstruct_dynamic(e, series, series[0], (4, 8, 8))
    assert torch.allclose(out, series + 1, atol=1e-5)
    assert torch.allclose(seen[1], out[0]) and torch.allclose(seen[2], out[1])


def test_resize_keeps_the_field_of_view():
    volume = Volume(torch.rand(4, 8, 8), np.diag([2.0, 2, 5, 1]), (5.0, 2.0, 2.0))
    out = resize_volume(volume, (8, 16, 16))
    corner = lambda v: v.affine @ [-0.5, -0.5, -0.5, 1]  # noqa: E731
    assert out.spacing == (2.5, 1.0, 1.0) and np.allclose(corner(out), corner(volume))


def test_a_3d_sample_of_a_cross_scale_model():
    """Without a size, `one-of` made `infer` take the depth of a 3D sample for a stack of slices."""
    operators = [{"type": "sr-image", "img_size": (16, 16, 16), "factor": f} for f in (2, 4)]
    e = engine(physics={"type": "one-of", "operators": operators}, pattern={"type": "which", "n": 2})
    x = truth((16, 16, 16), 1)
    e.physics.update(which=torch.tensor([1]))
    y = e.physics.A(x)[0]
    out = reconstruct_measurements(e, Volume(x[0, 0], extra={"y": y, "which": torch.tensor(1)}))
    assert out.shape == (16, 16, 16) and torch.allclose(out, e.physics.init(y[None])[0, 0])
