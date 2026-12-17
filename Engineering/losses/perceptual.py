"""Perceptual loss: L1 between the features of a frozen network on the output and on the target, summed over its levels.

Original: NCC1701 Engineering/pLoss/perceptual_loss.py (identical logic in DDoS, FTSuperResDynMRI and superres), Copyright
2020 Soumick Chatterjee & OvGU:ESF:MEMoRIAL; the backbones are `unet3Dds` (the 3D vessel-segmentation U-Net of the FT/DDoS
papers, our `unet-vseg`), `unet2D` (our `unet3d` with `is3D=False`), `resnext1012D` and `densenet161`.
Changes: no device argument and no weight path inside the code (the weights exist in no repository: `weights` is required
for the in-house backbones, and torchvision ones need `weights` or an explicit `pretrained=True`, so nothing is downloaded
silently); the backbone's parameters are frozen (the original set `requires_grad` on modules, which did nothing) and its
batch norms stay in evaluation mode when the loss is in training mode; only the output side builds a graph; the mean and
standard deviation are buffers; the SSIM options are gone (they were applied to feature maps with more than one channel,
which they cannot take); the unfinished `resnet2D` is gone; DenseNet blocks 3 to 5 start with the transition before them
(the original skipped it, so the channels did not fit). The original's `densenet161` also stopped with "weights not available".
"""
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from . import register_loss

# the levels of a torchvision network: (first conv, replaced by a 1-channel one) and the blocks that make a level
_TORCHVISION = {
    "resnext1012D": (torchvision.models.resnext101_32x8d, "conv1", "fc",
                     lambda m: [nn.Sequential(m.conv1, m.bn1, m.relu), nn.Sequential(m.maxpool, m.layer1), m.layer2,
                                m.layer3, m.layer4]),
    "densenet161": (torchvision.models.densenet161, "features.conv0", "classifier",
                    lambda m: [nn.Sequential(m.features.conv0, m.features.norm0, m.features.relu0),
                               nn.Sequential(m.features.pool0, m.features.denseblock1),
                               *(nn.Sequential(getattr(m.features, f"transition{i}"), getattr(m.features, f"denseblock{i + 1}"))
                                 for i in (1, 2, 3))]),
}


def _load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    return state.get("state_dict", state)


def _one_channel(model, first):
    """The model with a 1-channel first convolution of the same geometry; the weights are the sum over the input channels."""
    parent = model.get_submodule(first.rpartition(".")[0]) if "." in first else model
    name = first.rpartition(".")[2]
    old = getattr(parent, name)
    new = nn.Conv2d(1, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
    if old.in_channels != 1:
        new.weight.data = old.weight.data.sum(1, keepdim=True)
    setattr(parent, name, new)


def _torchvision(loss_model, weights, pretrained):
    ctor, first, head, levels = _TORCHVISION[loss_model]
    if (weights is None) == (not pretrained):
        raise ValueError(f"{loss_model} needs exactly one of `weights` (a state dict of the 1-channel network, 33 outputs, "
                         "as the original trained it) and `pretrained: true` (the ImageNet weights, downloaded)")
    if pretrained:
        from huggingface_hub import constants

        url = torchvision.models.get_model_weights(ctor).DEFAULT.url
        there = Path(torch.hub.get_dir(), "checkpoints", Path(url).name).is_file()
        if constants.HF_HUB_OFFLINE and not there:  # torchvision would download them regardless of the Hugging Face switch
            raise RuntimeError(f"{loss_model}: `pretrained: true` downloads the ImageNet weights, but offline mode is on")
    model = ctor(weights="DEFAULT" if pretrained else None)
    _one_channel(model, first)
    if weights is not None:
        classifier = getattr(model, head)
        setattr(model, head, nn.Linear(classifier.in_features, 33, bias=classifier.bias is not None))
        model.load_state_dict(_load(weights))
    return levels(model)


@register_loss("perceptual")
class PerceptualLoss(nn.Module):
    """`loss_model` is `unet3Dds` (3D, `weights` required), `unet2D` (2D, `weights` required), `resnext1012D` or
    `densenet161` (2D, `weights` or `pretrained`). `n1` is the width of the in-house U-Nets (64 for the published ones).
    `n_level` levels are used; the papers use 3. `resize` is the size both images are resized to before the backbone."""

    def __init__(self, loss_model="unet3Dds", weights=None, pretrained=False, n_level=3, resize=None, mean=None, std=None,
                 n1=64):
        super().__init__()
        if loss_model in ("unet3Dds", "unet2D"):
            if weights is None:
                raise ValueError(f"{loss_model} needs `weights`: the path of its trained state dict (none is shipped)")
            from patternenhancer.Bridge.WarpDrives.DDoS.UNet import UNet
            from patternenhancer.Bridge.WarpDrives.DDoS.VSeg import UNetVSeg

            if loss_model == "unet3Dds":
                net = UNetVSeg(n1=n1)
                levels = [net.Conv1, nn.Sequential(net.Maxpool1, net.Conv2), nn.Sequential(net.Maxpool2, net.Conv3),
                          nn.Sequential(net.Maxpool3, net.Conv4), nn.Sequential(net.Maxpool4, net.Conv5)]
            else:
                net = UNet(wf=round(math.log2(n1)), depth=5, up_mode="upsample", is3D=False)
                levels = [net.down_path[0].block, *(nn.Sequential(nn.AvgPool2d(2), net.down_path[i].block) for i in (1, 2, 3))]
            net.load_state_dict(_load(weights))
        elif loss_model in _TORCHVISION:
            levels = _torchvision(loss_model, weights, pretrained)
        else:
            raise ValueError(f"unknown loss_model {loss_model!r}: unet3Dds, unet2D, resnext1012D or densenet161")
        self.blocks = nn.ModuleList(levels[:n_level]).requires_grad_(False).eval()
        self.resize = resize
        for name, value in (("mean", mean), ("std", std)):
            self.register_buffer(name, None if value is None else torch.tensor(value, dtype=torch.float32))

    def train(self, mode=True):
        super().train(mode)
        self.blocks.eval()  # the frozen backbone must not update its batch-norm statistics
        return self

    def forward(self, out, target):
        if self.mean is not None:
            shape = (1, -1) + (1,) * (out.dim() - 2)
            out, target = ((t - self.mean.view(shape)) / self.std.view(shape) for t in (out, target))
        if self.resize:
            mode = "trilinear" if out.dim() == 5 else "bilinear"
            out, target = (F.interpolate(t, size=self.resize, mode=mode, align_corners=False) for t in (out, target))
        loss = 0.0
        for block in self.blocks:
            out = block(out)
            with torch.no_grad():
                target = block(target)
            loss = loss + F.l1_loss(out, target)
        return loss
