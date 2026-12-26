"""Ensemble of moment heads: one logit per action and basis subset."""

from __future__ import annotations

import torch
from torch import nn

from arbiter.models.mlp import mlp


class MomentCritic(nn.Module):
    def __init__(self, inputs: int, n_actions: int, n_moments: int, hidden: int, heads: int):
        super().__init__()
        self.shape = (n_actions, n_moments)
        self.heads = nn.ModuleList(mlp(inputs, n_actions * n_moments, hidden) for _ in range(heads))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits of shape (heads, B, actions, moments)."""
        return torch.stack([h(x).view(len(x), *self.shape) for h in self.heads])
