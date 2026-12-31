"""Baseline 2: a joint return critic trained with an MMD loss, and the conditioned actor.

The critic predicts particles of the remaining discounted return of every task objective at
once, so their dependence is kept. P(F | x, a) is the share of particles whose failure
pattern satisfies F, for any formula. Actor, multiplier and utility critic are ARBITER's.
"""

from __future__ import annotations

import itertools

import numpy as np
import torch
from torch import nn

from arbiter.algo.neural import NeuralArbiter
from arbiter.logic.formula import Formula
from arbiter.models.mlp import mlp
from arbiter.risk.features import TIE_TOL

PARTICLES = 64  # over all heads
BANDWIDTHS = (0.1, 0.5, 2.0, 8.0)  # of the Gaussian kernels, in squared return units


def mmd(x: torch.Tensor, y: torch.Tensor, *, constant: bool = True) -> torch.Tensor:
    """Squared MMD between particle sets (..., n, k) and (..., m, k), averaged over the batch.

    Without `constant`, the term in `y` alone is left out: same gradient in `x`, much cheaper.
    """

    def kernel(a, b):
        d2 = (a.unsqueeze(-2) - b.unsqueeze(-3)).pow(2).sum(-1)
        return sum(torch.exp(-d2 / h) for h in BANDWIDTHS).mean((-1, -2))

    value = kernel(x, x) - 2 * kernel(x, y)
    return (value + kernel(y, y) if constant else value).mean()


class ParticleCritic(nn.Module):
    """One network per head, each giving its own particles for every action."""

    def __init__(self, inputs: int, n_actions: int, k: int, hidden: int, heads: int) -> None:
        super().__init__()
        self.shape = (n_actions, PARTICLES // heads, k)
        size = n_actions * self.shape[1] * k
        self.heads = nn.ModuleList(mlp(inputs, size, hidden) for _ in range(heads))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Shape (heads, B, actions, particles, tasks)."""
        return torch.stack([h(x).view(len(x), *self.shape) for h in self.heads])


class DistributionalCritic(NeuralArbiter):
    """What baselines 2 and 3 share: they predict returns, not events, and need no basis."""

    def __init__(self, mdp, queries, *, thresholds, seed, config=None, order=0) -> None:
        super().__init__(mdp, queries, thresholds=thresholds, order=order, seed=seed, config=config)
        if self.config.rule_loss:
            raise ValueError("rule_loss applies to event critics only")

    def _decodes(self, F: Formula) -> bool:
        return True

    def _discounted(self, returns: torch.Tensor, slack: np.ndarray, t: np.ndarray):
        """Whether each predicted return-to-go misses its slack: c - gamma^t G >= 0."""
        scale = self._tensor(self.mdp.gamma ** np.asarray(t, dtype=float))
        c = self._tensor(slack[:, self.tasks])
        shape = (len(c),) + (1,) * (returns.ndim - 2) + (len(self.tasks),)
        return c.view(shape) - scale.view(len(c), *(1,) * (returns.ndim - 1)) * returns >= -TIE_TOL

    def _sample_next(self, pi2: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Values (B, actions, n, k): for each of the n, draw the next action from pi2."""
        cdf = pi2.cpu().numpy().astype(float).cumsum(1)
        n = values.shape[2]
        u = self.rng.random((len(cdf), n)) * cdf[:, -1:]
        actions = (cdf[:, None, :] < u[:, :, None]).sum(2).clip(max=self.n_actions - 1)
        rows = torch.arange(len(cdf), device=values.device)[:, None]
        columns = torch.arange(n, device=values.device)[None]
        return values[rows, torch.as_tensor(actions, device=values.device), columns]


class JointMMD(DistributionalCritic):
    def __init__(self, mdp, queries, **kwargs) -> None:
        super().__init__(mdp, queries, **kwargs)
        k = len(self.tasks)
        bits = np.array(list(itertools.product((0, 1), repeat=k)))[:, ::-1]
        self._atoms = np.zeros((len(bits), self.d), dtype=int)
        self._atoms[:, self.tasks] = bits
        self._powers = torch.as_tensor(2 ** np.arange(k), device=self.config.device)

    def _make_critic(self, inputs: int) -> nn.Module:
        cfg = self.config
        return ParticleCritic(inputs, self.n_actions, len(self.tasks), cfg.hidden, cfg.heads)

    def _coefficients(self, F: Formula) -> torch.Tensor:
        """F on every failure pattern: P(F) is linear in the pattern probabilities."""
        if F not in self._alpha:
            self._alpha[F] = self._tensor(F.evaluate(self._atoms)[None])
        return self._alpha[F]

    def _patterns(self, particles: torch.Tensor, slack: np.ndarray, t: np.ndarray):
        """Share of particles (B, actions, n, k) in each failure pattern: (B, actions, 2^k)."""
        failed = self._discounted(particles, slack, t)
        codes = (failed * self._powers).sum(-1)
        return nn.functional.one_hot(codes, len(self._atoms)).float().mean(-2)

    def _outputs(self, x, slack, t) -> torch.Tensor:
        particles = self.moments(x).movedim(0, 2).flatten(2, 3)  # pool the heads
        return self._patterns(particles, slack, t)

    def _critic_term(self, F, predicted, slack2, ends, x2, pi2, reward):
        """`predicted`: (heads, B, particles, tasks)."""
        with torch.no_grad():
            after = self._target[1](x2).movedim(0, 2).flatten(2, 3)
            after = self._sample_next(pi2, after)
            now = self._tensor(reward[:, self.tasks])[:, None, :]
            target = now + self.mdp.gamma * torch.where(ends[:, :, None], 0.0, after)
        return mmd(predicted, target.expand(len(predicted), *target.shape), constant=False), None
