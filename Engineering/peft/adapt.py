"""Load a parent's weights into a network that is not exactly the same: other channels, new layers, or 3D instead of 2D."""
import torch

from .methods import _under, check_layers


def _depth_kernel(module, how):
    """Weights of the copies of a 2D kernel along the new depth axis."""
    k = module.kernel_size[0]
    # an output slice of a transposed convolution only sees every stride-th tap
    step = module.stride[0] if module.transposed else 1
    if how == "mean":
        return torch.tensor([1 / len(range(i % step, k, step)) for i in range(k)])
    taps = torch.zeros(k)
    taps[k // 2:k // 2 + step] = 1
    return taps


def inflate(state, net, how):
    """2D kernels of `state` turned into 3D ones where `net` has a 3D layer, so that a volume that is constant along the
    depth gives the 2D result.

    mean    the kernel divided by its depth. Exact away from the first and last slices, and everywhere if all padding is
            reflection or replication. The zero-padded strided layers of ReconResNet see zeros beyond the volume, and
            its instance norm spreads that error: there the output is only close to the 2D one
    centre  the kernel in the middle of the depth, zeros around it: exact everywhere. The 3D network starts as the 2D one
            applied slice by slice (but for the slices skipped by strided layers), without averaging slices
    """
    if how not in ("mean", "centre"):
        raise ValueError(f"inflate={how!r} is not 'mean' or 'centre'")
    out = dict(state)
    for name, module in net.named_modules():
        key = f"{name}.weight"
        if len(getattr(module, "kernel_size", ())) == 3 and key in state and state[key].ndim == 4:
            if module.kernel_size[0] < (module.stride[0] if module.transposed else 1):
                raise ValueError(f"{name}: a stride larger than the kernel leaves gaps")
            out[key] = state[key][:, :, None] * _depth_kernel(module, how).to(state[key].device).view(1, 1, -1, 1, 1)
    return out


def load_adapted(net, state, reinit=(), inflate_mode=None):
    """Copy everything from `state` but the layers named in `reinit`, which keep their fresh initialisation.

    Fails with the list of all tensors that are missing, left over or of another shape and not under a named layer.
    Returns the fresh layers of `net`: they must be trained fully, whatever the fine-tuning method.
    """
    own = net.state_dict()
    check_layers(net, [layer for layer in reinit if not any(_under(k, [layer]) for k in state)])
    if inflate_mode:
        state = inflate(state, net, inflate_mode)
    state = {k: v for k, v in state.items() if not _under(k, reinit)}
    expected = {k for k in own if not _under(k, reinit)}
    shape = {k: tuple(v.shape) for k, v in state.items()}
    problems = [f"{k}: parent {shape.get(k, 'has none')}, network {tuple(own[k].shape) if k in own else 'has none'}"
                for k in sorted(expected | state.keys()) if k not in expected or shape.get(k) != tuple(own[k].shape)]
    if problems:
        raise ValueError("the parent does not fit; name these layers under `reinit` in the adapt block, or change its "
                         "arch_args:\n  " + "\n  ".join(problems))
    net.load_state_dict({**own, **state})
    return [layer for layer in reinit if any(_under(k, [layer]) for k in own)]
