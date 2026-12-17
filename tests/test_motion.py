import pytest
import torch

from patternenhancer.Engineering.physics.fft import fftc
from patternenhancer.Engineering.simulate.motion import MotionSimulator, corrupt, move


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize("shape", [(2, 31, 31), (1, 4, 31, 31)])
def test_move_is_exact_for_right_angles_and_whole_pixels(shape):
    x = torch.randn(shape, dtype=torch.complex128)
    assert torch.allclose(move(x, 90), torch.rot90(x, 1, (-2, -1)))
    assert torch.allclose(move(x, 0, 2, -3), x.roll((2, -3), (-2, -1)))
    assert torch.allclose(move(x, -90, 2, -3), torch.rot90(x, -1, (-2, -1)).roll((2, -3), (-2, -1)))


def test_rotation_by_a_small_angle():
    """A Gaussian blob off the centre ends up where the rotation matrix puts it."""
    i = torch.arange(64, dtype=torch.float64) - 32

    def blob(row, column):
        return torch.exp(-((i[:, None] - row) ** 2 + (i - column) ** 2) / 18)[None]

    a = torch.deg2rad(torch.tensor(5.0, dtype=torch.float64))
    want = blob(-12 * a.sin() + 1, 12 * a.cos() - 2)
    assert torch.allclose(move(blob(0, 12) + 0j, 5, 1, -2).real, want, atol=1e-3)


@pytest.mark.parametrize("shape", [(1, 32, 36), (2, 3, 32, 36)])
@pytest.mark.parametrize("axis", [-2, -1])
def test_translation_changes_only_the_phase_of_moved_lines(shape, axis):
    x = torch.rand(shape, dtype=torch.float64)
    before, after = fftc(x + 0j), fftc(corrupt(x, gen(), segments=6, degrees=0, axis=axis))
    inside = (slice(1, None), slice(1, None))  # the unpaired Nyquist line of an even size has no defined shift
    assert torch.allclose(before.abs()[..., *inside], after.abs()[..., *inside])
    lines = (before - after).abs().movedim(axis, 0).flatten(1).amax(1) > 1e-6
    assert not lines[len(lines) // 2]
    assert 0 < lines.sum() < len(lines)
    other = (before - after).abs().movedim(-3 - axis, 0).flatten(1).amax(1) > 1e-6
    assert other.all()  # motion is per phase-encode line, never per readout sample


def test_rotation_changes_the_magnitudes():
    x = torch.rand(1, 32, 32)
    assert (fftc(corrupt(x, gen(), translation=0)).abs() - fftc(x).abs()).abs().max() > 1e-2


def test_no_motion_is_the_identity():
    x = torch.rand(1, 32, 36)
    assert torch.allclose(corrupt(x, gen(), degrees=0, translation=0).real, x, atol=1e-6)
    assert torch.allclose(corrupt(x, gen(), segments=1).real, x, atol=1e-6)


@pytest.mark.parametrize("bad", [{"segments": 0}, {"segments": 33}, {"axis": 1}])
def test_bad_arguments(bad):
    with pytest.raises(ValueError):
        corrupt(torch.rand(1, 32, 32), gen(), **bad)


def test_simulator_depends_only_on_the_seed_of_each_sample():
    x = torch.rand(1, 1, 32, 32).expand(3, -1, -1, -1)
    simulate = MotionSimulator(segments=5)
    state = torch.get_rng_state()
    out = simulate(x, [7, 8, 7])
    assert torch.equal(state, torch.get_rng_state())
    assert out["y"] is None and out["params"] == {} and out["x"] is x and out["x0"].shape == x.shape
    assert torch.equal(out["x0"][0], out["x0"][2])
    assert not torch.allclose(out["x0"][0], out["x0"][1], atol=1e-3)
    assert torch.equal(simulate(x[:1], [8])["x0"][0], out["x0"][1])


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_same_motion_on_the_gpu():
    x = torch.rand(1, 1, 4, 32, 32)
    cpu, gpu = (MotionSimulator()(x.to(d), [3])["x0"].cpu() for d in ("cpu", "cuda"))
    assert torch.allclose(cpu, gpu, atol=1e-5)
