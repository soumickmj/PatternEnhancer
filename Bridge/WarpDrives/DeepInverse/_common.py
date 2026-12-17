"""Slices of a volume as a batch of 2D images, and the pretrained weights of DeepInverse."""
import torch

# Hugging Face repository, file, revision. All BSD-3-Clause by their model cards. `third_party` in Cargo/weights.lock.json
# lists the same files with their hashes, for the container image that has every weight inside.
WEIGHTS = {"drunet": ("deepinv/drunet", "drunet_deepinv_gray_finetune_26k.pth", "7e079a6800958ae777b48e41fc1202a2ee21ecbe"),
           "ram": ("deepinv/ram", "ram.pth.tar", "9e40ae5e11670b0a0ae92024687daac2dfd4c0d5")}


def pretrained_state(name, pretrained):
    """`pretrained`: a local file, or True to download the published weights once into HF_HOME. Never runs pickled code."""
    if pretrained is True:
        from huggingface_hub import hf_hub_download

        repo, file, revision = WEIGHTS[name]
        pretrained = hf_hub_download(repo, file, revision=revision)  # fails at once when HF_HUB_OFFLINE=1 and not cached
    return torch.load(pretrained, map_location="cpu", weights_only=True)


def unstack(x, axis):
    """(B, C, D, H, W) -> (B * n, C, ...): the n slices across spatial `axis` (-3, -2 or -1)."""
    return x.movedim(axis, 1).flatten(0, 1)


def stack(x, axis, batch):
    return x.unflatten(0, (batch, -1)).movedim(1, axis)


class Loaded(torch.nn.Module):
    """A network that refuses to run on random weights: `loaded` becomes true with the published or a saved state dict."""

    def __init__(self):
        super().__init__()
        self.register_buffer("loaded", torch.tensor(False))

    def check(self):
        if not self.loaded:
            raise RuntimeError("this model has no weights: give `pretrained` (a file, or true to download them), or load a "
                               "weight folder")
