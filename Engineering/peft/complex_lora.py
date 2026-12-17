"""LoRA for complex convolutions, which Hugging Face PEFT does not cover.

Works in weight space, so it fits native `torch.cfloat` convolutions and the torchcomplex ones alike (those apply one cfloat
weight through four real calls, so there is no inner real layer to wrap), with any stride, padding mode and groups.

Use: `parametrize.register_parametrization(conv, "weight", LowRank(conv.weight, rank, alpha))`; afterwards
`parametrize.remove_parametrizations(conv, "weight", leave_parametrized=True)` merges and `False` removes the update.
"""
import math

import torch
from torch import nn


class LowRank(nn.Module):
    """W -> W + (alpha / rank) * B A, with the kernel flattened to (out, in * kernel size); B starts at 0."""

    def __init__(self, weight, rank, alpha):
        super().__init__()
        self.scale = alpha / rank
        like = {"dtype": weight.dtype, "device": weight.device}
        rows, columns = weight.flatten(1).shape
        self.lora_A = nn.Parameter(torch.randn(rank, columns, **like) / math.sqrt(columns))
        self.lora_B = nn.Parameter(torch.zeros(rows, rank, **like))

    def forward(self, weight):
        return weight + self.scale * (self.lora_B @ self.lora_A).view_as(weight)
