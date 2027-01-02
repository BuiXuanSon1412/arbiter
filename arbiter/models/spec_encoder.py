"""Tree encoder of a formula and its remaining budgets."""

from __future__ import annotations

import torch
from torch import nn

from arbiter.logic.formula import Atom, Formula


class SpecEncoder(nn.Module):
    """Leaves see the objective index and its slack; k-of-n nodes pool their children.

    "sum" also passes the counts k and n. Both grow with the width of a rule, past what
    training on narrow rules has seen. "mean" averages instead and passes 1/k and 1/n.
    `norm` also gives the summary of every part, and of the rule, one fixed size.
    """

    def __init__(self, d: int, width: int = 64, pool: str = "sum", norm: bool = False) -> None:
        super().__init__()
        if pool not in ("sum", "mean"):
            raise ValueError(f"unknown pooling {pool!r}")
        self.d, self.width, self.pool = d, width, pool
        self.leaf = nn.Sequential(nn.Linear(d + 1, width), nn.ReLU(), nn.Linear(width, width))
        self.node = nn.Sequential(nn.Linear(width + 3, width), nn.ReLU(), nn.Linear(width, width))

        self.norm = nn.LayerNorm(width) if norm else None

    def forward(self, F: Formula, slack: torch.Tensor) -> torch.Tensor:
        """`slack` is (B, d); returns (B, width)."""
        out = self._summary(F, slack)
        return out if self.norm is None else self.norm(out)

    def _summary(self, F: Formula, slack: torch.Tensor) -> torch.Tensor:
        batch = len(slack)
        if isinstance(F, Atom):
            index = torch.zeros(batch, self.d, device=slack.device)
            index[:, F.index] = 1.0
            return self.leaf(torch.cat([index, slack[:, F.index : F.index + 1]], dim=1))
        children = sum(self.forward(a, slack) for a in F.args)
        n = len(F.args)
        if self.pool == "mean":
            children, counts = children / n, [F.k / n, 1 / F.k, 1 / n]
        else:
            counts = [F.k / n, float(F.k), float(n)]
        shape = torch.tensor(counts, device=slack.device).expand(batch, 3)
        return self.node(torch.cat([children, shape], dim=1))
