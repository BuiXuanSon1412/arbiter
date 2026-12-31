"""Baseline 3: one implicit quantile network per task objective (IQN), joined afterwards.

The critic learns each objective's return law on its own, so the dependence between them is
lost. The marginal failure probabilities are combined either as if independent, or by the
Frechet upper bound, the largest P(F) any coupling with those marginals allows.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from arbiter.algo.dual import feasible_interval
from arbiter.baselines.fixed_basis import fixed_basis
from arbiter.baselines.joint_mmd import DistributionalCritic
from arbiter.logic.formula import Formula
from arbiter.logic.mobius import mobius
from arbiter.risk.interval_lp import upper_vertices

COSINES = 64
TRAIN_LEVELS = 8  # random levels per head and side of the loss (N = N' of IQN)
RISK_LEVELS = 32  # fixed levels over all heads that give a probability (K of IQN)


def quantile_loss(predicted: torch.Tensor, target: torch.Tensor, taus: torch.Tensor):
    """Quantile Huber loss. predicted (B, k, n) at levels taus (B, n); target (B, k, m)."""
    error = target.unsqueeze(-2) - predicted.unsqueeze(-1)  # (B, k, n, m)
    huber = torch.where(error.abs() <= 1, 0.5 * error.pow(2), error.abs() - 0.5)
    weight = (taus[:, None, :, None] - (error.detach() < 0).float()).abs()
    return (weight * huber).mean(-1).sum(-1).mean()


class QuantileCritic(nn.Module):
    def __init__(self, inputs: int, n_actions: int, k: int, hidden: int, heads: int) -> None:
        super().__init__()
        self.shape = (n_actions, k)
        self.heads = nn.ModuleList(
            nn.ModuleDict(
                {
                    "state": nn.Linear(inputs, hidden),
                    "level": nn.Linear(COSINES, hidden),
                    "out": nn.Sequential(
                        nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_actions * k)
                    ),
                }
            )
            for _ in range(heads)
        )

    def forward(self, x: torch.Tensor, taus: torch.Tensor) -> torch.Tensor:
        """taus (heads, B, n) -> quantiles (heads, B, actions, n, tasks)."""
        frequencies = math.pi * torch.arange(1, COSINES + 1, device=x.device)
        values = []
        for head, tau in zip(self.heads, taus, strict=True):
            level = torch.relu(head["level"](torch.cos(tau[..., None] * frequencies)))
            state = torch.relu(head["state"](x))[:, None, :]
            z = head["out"](state * level).view(*tau.shape, *self.shape)
            values.append(z.movedim(1, 2))
        return torch.stack(values)


class MarginalIQN(DistributionalCritic):
    def __init__(self, mdp, queries, *, bounds: str, **kwargs) -> None:
        if bounds not in ("independent", "frechet"):
            raise ValueError("bounds must be 'independent' or 'frechet'")
        self.bounds = bounds
        super().__init__(mdp, queries, **kwargs)
        self._singles = fixed_basis(self.tasks, 1)

    def _make_critic(self, inputs: int) -> nn.Module:
        cfg = self.config
        return QuantileCritic(inputs, self.n_actions, len(self.tasks), cfg.hidden, cfg.heads)

    def _levels(self, batch: int) -> torch.Tensor:
        """Evenly spaced quantile levels, interleaved between the heads."""
        heads = self.config.heads
        levels = (np.arange(RISK_LEVELS) + 0.5) / RISK_LEVELS
        split = levels[: RISK_LEVELS // heads * heads].reshape(-1, heads).T
        return self._tensor(split)[:, None].expand(-1, batch, -1)

    def _random_levels(self, batch: int) -> torch.Tensor:
        return self._tensor(self.rng.random((self.config.heads, batch, TRAIN_LEVELS)))

    def _outputs(self, x, slack, t) -> torch.Tensor:
        """Marginal failure probabilities (B, actions, tasks)."""
        quantiles = self.moments(x, self._levels(len(x))).movedim(0, 2).flatten(2, 3)
        return self._discounted(quantiles, slack, t).float().mean(-2)

    def _coefficients(self, F: Formula) -> torch.Tensor:
        if F not in self._alpha:
            if self.bounds == "frechet":  # dual vertices of the bound with singletons only
                vertices, used = upper_vertices(F, self._singles, self.d)
                rows = np.zeros((len(vertices), len(self._singles)))
                rows[:, [self._singles.index(S) for S in used]] = vertices
                self._alpha[F] = self._tensor(rows)
            else:
                terms = mobius(F, self.d)
                members = [[i in S for i in self.tasks] for S in terms]
                self._alpha[F] = (
                    torch.as_tensor(members, device=self.config.device),
                    self._tensor(np.array(list(terms.values()))),
                )
        return self._alpha[F]

    def _risk(self, F: Formula, outputs: torch.Tensor) -> torch.Tensor:
        if self.bounds == "frechet":
            moments = torch.cat([torch.ones_like(outputs[..., :1]), outputs], dim=-1)
            return (moments @ self._coefficients(F).T).amin(-1)
        members, alpha = self._coefficients(F)
        products = torch.where(members, outputs[..., None, :], 1.0).prod(-1)
        return products @ alpha

    def initial_risk(self, omega, query) -> float:
        marginals = self.initial_moments(omega, query)
        if self.bounds == "frechet":  # any number of events: the LP, not the vertices
            m_hat = dict(zip(self._singles[1:], marginals, strict=True))
            m_hat[frozenset()] = 1.0
            value = feasible_interval(query.F, self._singles, m_hat, self.d)[0].U
        else:
            value = self._risk(query.F, self._tensor(marginals)).item()
        return float(np.clip(value, 0, 1))

    def _predict(self, x, rows, actions):
        """Quantiles (heads, B, n, tasks) at random levels, and those levels."""
        taus = self._random_levels(len(x))
        return self.moments(x, taus)[:, rows, actions], taus

    def _critic_term(self, F, predicted_at, slack2, ends, x2, pi2, reward):
        predicted, taus = predicted_at
        with torch.no_grad():
            after = self._target[1](x2, self._random_levels(len(x2))).movedim(0, 2).flatten(2, 3)
            after = self._sample_next(pi2, after)
            now = self._tensor(reward[:, self.tasks])[:, None, :]
            target = now + self.mdp.gamma * torch.where(ends[:, :, None], 0.0, after)
        target = target.transpose(1, 2)
        losses = [
            quantile_loss(z.transpose(1, 2), target, tau)
            for z, tau in zip(predicted, taus, strict=True)
        ]
        return sum(losses) / len(losses), None
