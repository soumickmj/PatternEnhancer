import pytest
import scipy.signal
import torch

from patternenhancer.Engineering.physics.base import build_physics
from patternenhancer.Engineering.physics.fft import sinc_resize


@pytest.mark.parametrize("old,new", [(8, 13), (8, 14), (9, 14), (9, 15), (14, 8), (14, 9), (15, 8), (15, 9)])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_sinc_resize_equals_scipy(old, new, dtype):
    x = torch.randn(2, 3, old, 6, dtype=dtype)
    want = scipy.signal.resample(scipy.signal.resample(x.numpy(), new, axis=2), 7, axis=3)
    assert torch.allclose(sinc_resize(x, (new, 7)), torch.from_numpy(want))


@pytest.mark.parametrize("name,size", [("cartesian", (16, 18)), ("cartesian3d", (8, 16, 18))])
@pytest.mark.parametrize("fine", [1, 2])
def test_cartesian_adjoint(name, size, fine):
    physics = build_physics({"type": name, "img_size": size, "mask": torch.rand(size) > 0.5}).refine(fine)
    x = torch.randn(1, 1, *(n * fine for n in size), dtype=torch.cfloat)
    assert physics.relative_adjoint_error(x) < 1e-5


def test_cartesian_equals_deepinv():
    from deepinv.physics import MRI

    mask = (torch.rand(16, 18) > 0.5).float()
    x = torch.randn(2, 1, 16, 18, dtype=torch.cfloat)
    ours = build_physics({"type": "cartesian", "img_size": (16, 18), "mask": mask}).as_deepinv()
    theirs = MRI(mask=mask, img_size=(16, 18))
    two = torch.cat([x.real, x.imag], 1)
    assert torch.allclose(ours.A(two), theirs.A(two), atol=1e-6)
    assert torch.allclose(ours.A_adjoint(two), theirs.A_adjoint(two), atol=1e-6)


def test_fine_grid_keeps_the_scale():
    physics = build_physics({"type": "cartesian", "img_size": (16, 16)})
    y = physics.refine(2).A(torch.ones(1, 1, 32, 32))
    assert torch.allclose(physics.init(y).real, torch.ones(16, 16), atol=1e-5)


@pytest.mark.parametrize("n", [32, 33])
def test_fine_grid_does_not_shift_the_image(n):
    def blob(size, step):
        z = (torch.arange(size) + 0.5) * step - 0.5
        return torch.exp(-((z - 15.3) ** 2) / 18)

    physics = build_physics({"type": "cartesian", "img_size": (n, n)})
    x0 = physics.init(physics.refine(2).A((blob(2 * n, 0.5)[:, None] * blob(2 * n, 0.5))[None, None])).real[0, 0]
    assert abs(float((x0.sum(1) * torch.arange(n)).sum() / x0.sum()) - 15.3) < 0.02
