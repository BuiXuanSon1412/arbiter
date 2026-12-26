"""Tree encoder of a formula and its remaining budgets."""

from __future__ import annotations

import torch
from torch import nn

from arbiter.logic.formula import Atom, Formula


class SpecEncoder(nn.Module):
    """Leaves see the objective index and its slack; k-of-n nodes sum their children."""

    def __init__(self, d: int, width: int = 64) -> None:
        super().__init__()
        self.d, self.width = d, width
        self.leaf = nn.Sequential(nn.Linear(d + 1, width), nn.ReLU(), nn.Linear(width, width))
        self.node = nn.Sequential(nn.Linear(width + 3, width), nn.ReLU(), nn.Linear(width, width))

    def forward(self, F: Formula, slack: torch.Tensor) -> torch.Tensor:
        """`slack` is (B, d); returns (B, width)."""
        batch = len(slack)
        if isinstance(F, Atom):
            index = torch.zeros(batch, self.d, device=slack.device)
            index[:, F.index] = 1.0
            return self.leaf(torch.cat([index, slack[:, F.index : F.index + 1]], dim=1))
        children = sum(self.forward(a, slack) for a in F.args)
        n = len(F.args)
        shape = torch.tensor([F.k / n, float(F.k), float(n)], device=slack.device).expand(batch, 3)
        return self.node(torch.cat([children, shape], dim=1))
