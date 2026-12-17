"""3D DenseNet (BC) with a 1x1x1 head, for image-to-image regression.

Original: DDoS models/densenet.py, from https://github.com/kenshohara/3D-ResNets-PyTorch (MIT, Hara et al.), adapted by
Soumick Chatterjee, OvGU. Changes: `generate_model(model_depth)` is the `depth` argument; the duplicated initialisation loop is gone; the defaults
are one input and one output channel (the original's were ImageNet classification). Parameter names are unchanged.
"""
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn

from patternenhancer.Bridge.Registry import Capability, register

_CONFIGS = {121: (6, 12, 24, 16), 169: (6, 12, 32, 32), 201: (6, 12, 48, 32), 264: (6, 12, 64, 48)}


class _DenseLayer(nn.Sequential):
    def __init__(self, num_input_features, growth_rate, bn_size, drop_rate):
        super().__init__()
        self.add_module("norm1", nn.BatchNorm3d(num_input_features))
        self.add_module("relu1", nn.ReLU(inplace=True))
        self.add_module("conv1", nn.Conv3d(num_input_features, bn_size * growth_rate, kernel_size=1, bias=False))
        self.add_module("norm2", nn.BatchNorm3d(bn_size * growth_rate))
        self.add_module("relu2", nn.ReLU(inplace=True))
        self.add_module("conv2", nn.Conv3d(bn_size * growth_rate, growth_rate, kernel_size=3, padding=1, bias=False))
        self.drop_rate = drop_rate

    def forward(self, x):
        new_features = super().forward(x)
        if self.drop_rate > 0:
            new_features = F.dropout(new_features, p=self.drop_rate, training=self.training)
        return torch.cat([x, new_features], 1)


class _DenseBlock(nn.Sequential):
    def __init__(self, num_layers, num_input_features, bn_size, growth_rate, drop_rate):
        super().__init__()
        for i in range(num_layers):
            self.add_module(f"denselayer{i + 1}",
                            _DenseLayer(num_input_features + i * growth_rate, growth_rate, bn_size, drop_rate))


class _Transition(nn.Sequential):
    def __init__(self, num_input_features, num_output_features, no_pool=True):
        super().__init__()
        self.add_module("norm", nn.BatchNorm3d(num_input_features))
        self.add_module("relu", nn.ReLU(inplace=True))
        self.add_module("conv", nn.Conv3d(num_input_features, num_output_features, kernel_size=1, bias=False))
        if not no_pool:
            self.add_module("pool", nn.AvgPool3d(kernel_size=2, stride=2))


@register("densenet3d", Capability(task=("recon", "sr", "denoise"), dim=("3d",), memory="high"),
          paper="10.1016/j.artmed.2021.102196")
class DenseNet(nn.Module):
    """Without pooling (`no_pool`), the output has the input's size. `depth` (121, 169, 201, 264) sets the block
    configuration of the 3D-ResNets repository, `block_config` overrides it."""

    def __init__(self, n_input_channels=1, conv1_kernel=7, conv1_stride=1, no_pool=True, growth_rate=32,
                 block_config=(6, 12, 24, 16), num_init_features=64, bn_size=4, drop_rate=0, num_classes=1,
                 depth=None):
        super().__init__()
        if depth is not None:
            block_config = _CONFIGS[depth]
        layers = [("conv1", nn.Conv3d(n_input_channels, num_init_features, kernel_size=conv1_kernel,
                                      stride=conv1_stride, padding=conv1_kernel // 2, bias=False)),
                  ("norm1", nn.BatchNorm3d(num_init_features)), ("relu1", nn.ReLU(inplace=True))]
        if not no_pool:
            layers.append(("pool1", nn.MaxPool3d(kernel_size=3, stride=2, padding=1)))
        self.model = nn.Sequential(OrderedDict(layers))
        num_features = num_init_features
        for i, num_layers in enumerate(block_config):
            self.model.add_module(f"denseblock{i + 1}", _DenseBlock(num_layers, num_features, bn_size, growth_rate, drop_rate))
            num_features += num_layers * growth_rate
            if i != len(block_config) - 1:
                self.model.add_module(f"transition{i + 1}", _Transition(num_features, num_features // 2, no_pool))
                num_features //= 2
        self.model.add_module("norm5", nn.BatchNorm3d(num_features))
        self.model.add_module("finconv", nn.Conv3d(num_features, num_classes, kernel_size=1))

        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.model(x)
