"""Vector-valued critic of the discounted return."""

from __future__ import annotations

import torch
from torch import nn

from arbiter.models.mlp import mlp


class UtilityCritic(nn.Module):
    def __init__(self, inputs: int, n_actions: int, d: int, hidden: int) -> None:
        super().__init__()
        self.shape = (n_actions, d)
        self.net = mlp(inputs, n_actions * d, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(len(x), *self.shape)
