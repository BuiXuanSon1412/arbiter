"""Discrete actor and the multiplier network."""

from __future__ import annotations

import torch
from torch import nn

from arbiter.models.mlp import mlp


class Actor(nn.Module):
    def __init__(self, inputs: int, n_actions: int, hidden: int) -> None:
        super().__init__()
        self.net = mlp(inputs, n_actions, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Action logits."""
        return self.net(x)


class Multiplier(nn.Module):
    """lambda = softplus(g(omega, embed(F), delta))."""

    def __init__(self, inputs: int, hidden: int) -> None:
        super().__init__()
        self.net = mlp(inputs, 1, hidden)

    def logit(self, x: torch.Tensor) -> torch.Tensor:
        """g itself, which the dual ascent steps directly."""
        return self.net(x).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.softplus(self.logit(x))
