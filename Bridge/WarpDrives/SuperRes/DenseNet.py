"""The 3D DenseNet of the Beyond Nyquist repository (DenseNetModel.py), the first experiments of that paper.

Original: superres training/models/DenseNetModel.py (github.com/venkatesh-thiru/SuperRes), Copyright 2024 Venkatesh
Thiru, Shudarsan Saravanan and co-authors. Changes: none in the layers; parameter names are unchanged. Not the
`densenet3d` of the dynamic papers (that one has a 7x7x7 stem and a configurable head).
"""
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn

from patternenhancer.Bridge.Registry import Capability, register


class DenseLayer(nn.Sequential):
    def __init__(self, filters, growth_rate, bottle_neck_size, kernel_size):
        super().__init__()
        self.add_module("norm1", nn.BatchNorm3d(filters))
        self.add_module("relu1", nn.ReLU(inplace=True))
        self.add_module("conv1", nn.Conv3d(filters, bottle_neck_size * growth_rate, kernel_size=1, stride=1, padding=0))
        self.add_module("norm2", nn.BatchNorm3d(bottle_neck_size * growth_rate))
        self.add_module("relu2", nn.ReLU(inplace=True))
        self.add_module("conv2", nn.Conv3d(bottle_neck_size * growth_rate, growth_rate, kernel_size=kernel_size,
                                           stride=1, padding=(kernel_size - 1) // 2))

    def forward(self, x):
        return torch.cat([x, super().forward(x)], 1)


class DenseBlock(nn.Sequential):
    def __init__(self, num_layers, num_input_features, growth_rate, bottle_neck_size, kernel_size=3):
        super().__init__()
        for i in range(num_layers):
            self.add_module(f"denselayer{i + 1}", DenseLayer(num_input_features + i * growth_rate, growth_rate,
                                                              bottle_neck_size, kernel_size))


class Transition(nn.Sequential):
    def __init__(self, num_input_features, num_output_features):
        super().__init__()
        self.add_module("norm", nn.BatchNorm3d(num_input_features))
        self.add_module("relu", nn.ReLU(inplace=True))
        self.add_module("conv", nn.Conv3d(num_input_features, num_output_features, kernel_size=1, stride=1, padding=0))


@register("beyondnyquist-densenet", Capability(task=("sr", "recon", "denoise"), dim=("3d",), memory="high"),
          paper="10.3390/jimaging10090207")
class DenseNet(nn.Module):
    """Dense blocks at full resolution, transitions halve the channels; a 1x1x1 convolution and a ReLU end it."""

    def __init__(self, n_input_channel=1, growth_rate=12, block_config=(6, 12, 24, 16), num_init_features=64,
                 bottle_neck_size=4):
        super().__init__()
        self.features = nn.Sequential(OrderedDict([
            ("conv", nn.Conv3d(n_input_channel, num_init_features, kernel_size=3, stride=1, padding=1, bias=False)),
            ("norm1", nn.BatchNorm3d(num_init_features)), ("relu", nn.ReLU(inplace=True))]))
        num_features = num_init_features
        for i, num_layers in enumerate(block_config):
            self.features.add_module(f"denseblock{i + 1}", DenseBlock(num_layers, num_features, growth_rate,
                                                                      bottle_neck_size, kernel_size=3))
            num_features += growth_rate * num_layers
            if i != len(block_config) - 1:
                self.features.add_module(f"transition{i + 1}", Transition(num_features, num_features // 2))
                num_features //= 2
        self.features.add_module("final1x1", nn.Conv3d(num_features, 1, kernel_size=1, stride=1, padding=0))

    def forward(self, x):
        return F.relu(self.features(x))
