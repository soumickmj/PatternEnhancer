"""Turn legacy checkpoints into weight folders (model.safetensors, config.json, card)."""
from pathlib import Path

import torch
from safetensors.torch import load_file

from patternenhancer.Bridge.Registry import build_model, save_weight

# wrappers the original projects and Lightning put around the network
PREFIXES = ("model.", "net.", "module.", "_orig_mod.")


def read_state_dict(path, names):
    """State dict of a Lightning, `.pth.tar` or safetensors checkpoint of a network whose tensors are called `names`.

    Wrapper prefixes are taken off until the names fit, and what lies outside the wrapper (loss networks) is left out.
    """
    if Path(path).suffix == ".safetensors":
        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
    while not names <= state.keys():
        prefix = next((p for p in PREFIXES if any(k.startswith(p) for k in state)), None)
        if prefix is None:
            break  # load_state_dict lists what is missing
        state = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
    return state


def convert(checkpoint, folder, config, card):
    """`config` holds ReconEngine arguments. Fails if the checkpoint does not fit the architecture exactly."""
    net = build_model(config["arch"], **config.get("arch_args") or {})
    state = read_state_dict(checkpoint, net.state_dict().keys())
    net.load_state_dict(state, strict=True)
    return save_weight(folder, state, config, card)
