"""Baseline 6: keep the raw returns of the policy library and evaluate F on them directly."""

from __future__ import annotations

from collections.abc import Sequence
from math import log, sqrt

import numpy as np

from arbiter.envs.wrappers import failed
from arbiter.eval.rollout import stream_rng
from arbiter.logic.formula import Formula, Query
from arbiter.logic.splits import monotone_formula_count
from arbiter.risk.certificate import Deployment, select_mixture


def monotone_query_count(n_tasks: int, grid_size: int) -> int:
    """Every monotone formula at every grid threshold vector.

    This is the set ARBITER's certificate covers, and it is fixed without reading any split.
    """
    return monotone_formula_count(n_tasks) * grid_size**n_tasks


class ReturnBank:
    def __init__(self, returns: Sequence[np.ndarray]) -> None:
        """One (N, d) array of fresh returns per frozen policy, all with the same N."""
        self.returns = [np.asarray(Z, dtype=float) for Z in returns]
        if len({Z.shape for Z in self.returns}) != 1 or self.returns[0].ndim != 2:
            raise ValueError("every policy needs returns of the same shape (N, d)")

    @classmethod
    def from_laws(
        cls, laws: Sequence[tuple[np.ndarray, np.ndarray]], n_episodes: int, seed: int
    ) -> ReturnBank:
        """Draw certification episodes from each policy's exact return law."""
        returns = []
        for j, (Z, p) in enumerate(laws):
            counts = stream_rng("certify", seed, j).multinomial(n_episodes, p / p.sum())
            returns.append(np.repeat(Z, counts, axis=0))
        return cls(returns)

    def estimate(self, F: Formula, b: Sequence[float]) -> np.ndarray:
        """Empirical P(F) of every policy."""
        budget = np.asarray(b, dtype=float)
        return np.array([F.evaluate(failed(budget - Z).astype(int)).mean() for Z in self.returns])

    def utilities(self, omega: np.ndarray) -> np.ndarray:
        return np.array([Z.mean(axis=0) for Z in self.returns]) @ np.asarray(omega)

    def radius(self, *, n_queries: int, zeta: float) -> float:
        """Hoeffding radius valid for `n_queries` (formula, threshold) pairs at once.

        The count must cover every query that could be asked of these episodes, fixed
        before they are seen.
        """
        n_policies, n_episodes = len(self.returns), len(self.returns[0])
        return sqrt(log(2 * n_policies * n_queries / zeta) / (2 * n_episodes))

    def certify(
        self, queries: Sequence[Query], utilities: np.ndarray, *, n_queries: int, zeta: float
    ) -> Deployment:
        radius = self.radius(n_queries=n_queries, zeta=zeta)
        bounds = np.stack([np.minimum(self.estimate(q.F, q.b) + radius, 1.0) for q in queries])
        return select_mixture(bounds, np.array([q.delta for q in queries]), utilities)
