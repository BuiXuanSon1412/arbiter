"""Certified zero-shot selection from a frozen policy library (README section 5.3)."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from math import comb, log, sqrt

import numpy as np
from scipy.optimize import linprog

from arbiter.logic.formula import Formula, Query
from arbiter.risk.features import TIE_TOL, Subset
from arbiter.risk.interval_lp import interval

_TOL = 1e-9  # numerical slack of the LP solutions


def hoeffding_radius(
    *, d: int, order: int, grid_size: int, n_policies: int, zeta: float, n_episodes: int
) -> float:
    """eta = sqrt(log(2 M Gamma / zeta) / (2 N))."""
    gamma = sum(comb(d, k) * grid_size**k for k in range(1, order + 1))
    return sqrt(log(2 * n_policies * gamma / zeta) / (2 * n_episodes))


@dataclass(frozen=True)
class BankMoments:
    """Moments of every policy on a threshold grid.

    `moments[S]` has shape (n_policies, len(grid[i]) for i in sorted(S)).
    """

    d: int
    order: int
    n_policies: int
    grid: tuple[np.ndarray, ...]
    moments: dict[Subset, np.ndarray]

    @classmethod
    def from_returns(
        cls, returns: Sequence[np.ndarray], grid: Sequence[Sequence[float]], order: int
    ) -> BankMoments:
        """Empirical moments from one (N, d) array of returns per policy."""
        return cls.from_laws([(Z, np.full(len(Z), 1 / len(Z))) for Z in returns], grid, order)

    @classmethod
    def from_laws(
        cls,
        laws: Sequence[tuple[np.ndarray, np.ndarray]],
        grid: Sequence[Sequence[float]],
        order: int,
    ) -> BankMoments:
        """Exact moments from one (atoms of shape (n, d), probabilities) pair per policy."""
        d = len(grid)
        axes = tuple(np.unique(np.asarray(g, dtype=float)) for g in grid)
        for Z, p in laws:
            if Z.ndim != 2 or Z.shape != (len(p), d) or not np.all(np.isfinite(Z)):
                raise ValueError("returns must be a finite array of shape (n, d)")
        # fails[j][i][n, g] = 1{Z_i <= grid[i][g]}; a tie is a failure.
        fails = [[Z[:, i, None] <= axes[i] + TIE_TOL for i in range(d)] for Z, _ in laws]
        moments = {}
        for k in range(1, order + 1):
            for S in itertools.combinations(range(d), k):
                letters = "abcdefghijklmnopqrstuvwxy"[:k]
                spec = ",".join(["z"] + ["z" + c for c in letters]) + "->" + letters
                moments[frozenset(S)] = np.stack(
                    [
                        np.einsum(spec, p, *[fails[j][i].astype(float) for i in S])
                        for j, (_, p) in enumerate(laws)
                    ]
                )
        return cls(d, order, len(laws), axes, moments)


@dataclass(frozen=True)
class Deployment:
    """A certified mixture over the library, or a refusal."""

    weights: np.ndarray | None
    value: float | None
    risk_bounds: np.ndarray  # U_j per policy
    reason: str = ""

    @property
    def refused(self) -> bool:
        return self.weights is None

    def sample(self, rng: np.random.Generator) -> int:
        """Policy index for one episode."""
        if self.weights is None:
            raise RuntimeError("cannot sample from a refused deployment")
        return int(rng.choice(len(self.weights), p=self.weights))


def certify(
    bank_moments: BankMoments,
    eta: float,
    F: Formula,
    b: Sequence[float],
    delta: float,
    utilities: np.ndarray,
) -> Deployment:
    """Best mixture whose certified risk is at most `delta`, or a refusal."""
    utilities = _check_utilities(bank_moments, utilities)
    bounds = _risk_bounds(bank_moments, eta, F, b)
    result = select_mixture(bounds[None], np.array([delta]), utilities)
    return Deployment(result.weights, result.value, bounds, result.reason)


def certify_queries(
    bank_moments: BankMoments, eta: float, queries: Sequence[Query], utilities: np.ndarray
) -> Deployment:
    """Like `certify` with one constraint per query; `risk_bounds` is (n_queries, M)."""
    utilities = _check_utilities(bank_moments, utilities)
    bounds = np.stack([_risk_bounds(bank_moments, eta, q.F, q.b) for q in queries])
    return select_mixture(bounds, np.array([q.delta for q in queries]), utilities)


def select_mixture(bounds: np.ndarray, deltas: np.ndarray, utilities: np.ndarray) -> Deployment:
    """max w.u subject to bounds @ w <= deltas, w in the simplex.

    `bounds` is (n_queries, M): an upper bound on each policy's risk for each query.
    """
    if np.isnan(bounds).any():
        return Deployment(None, None, bounds, "inconsistent moments")
    if len(deltas) == 1:
        weights = _best_mixture(utilities, bounds[0], float(deltas[0]))
    else:
        weights = _mixture_lp(utilities, bounds, deltas)
    if weights is None:
        return Deployment(None, None, bounds, "no feasible mixture")
    return Deployment(weights, float(weights @ utilities), bounds)


def _mixture_lp(u: np.ndarray, bounds: np.ndarray, deltas: np.ndarray) -> np.ndarray | None:
    res = linprog(
        -u,
        A_ub=bounds,
        b_ub=deltas,
        A_eq=np.ones((1, len(u))),
        b_eq=[1.0],
        bounds=(0, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-10},
    )
    if res.status != 0:
        return None
    weights = np.clip(res.x, 0, None)
    weights /= weights.sum()
    # Never certify on the strength of a solver tolerance.
    return weights if np.all(bounds @ weights <= deltas + _TOL) else None


def _check_utilities(bank: BankMoments, utilities: np.ndarray) -> np.ndarray:
    utilities = np.asarray(utilities, dtype=float)
    if utilities.shape != (bank.n_policies,):
        raise ValueError("utilities do not match the bank")
    return utilities


def _risk_bounds(bank: BankMoments, eta: float, F: Formula, b: Sequence[float]) -> np.ndarray:
    """U_j for every policy; NaN where the moments are inconsistent."""
    if len(b) != bank.d:
        raise ValueError("b does not match the bank")
    if any(i >= bank.d for i in F.variables()):
        raise ValueError("the formula refers to an objective the bank has no events for")

    # Round b up to the grid. Above the grid, the event is taken to be certain.
    index = [int(np.searchsorted(g, x, side="left")) for g, x in zip(bank.grid, b, strict=True)]
    certain = {i for i, k in enumerate(index) if k == len(bank.grid[i])}
    bounds = np.empty(bank.n_policies)
    for j in range(bank.n_policies):
        m_hat, radius = {}, {}
        for S in bank.moments:
            open_ = S - certain
            if open_ and open_ not in bank.moments:
                continue  # a sparse basis lacks this moment; dropping S only widens
            if open_:
                m_hat[S] = float(bank.moments[open_][(j, *[index[i] for i in sorted(open_)])])
                radius[S] = eta
            else:
                m_hat[S], radius[S] = 1.0, 0.0
        result = interval(F, [frozenset(), *m_hat], m_hat, radius, bank.d)
        bounds[j] = result.U
    return bounds


def _best_mixture(u: np.ndarray, U: np.ndarray, delta: float) -> np.ndarray | None:
    """max w.u subject to w.U <= delta, w in the simplex.

    With one constraint an optimal vertex mixes at most two policies, so all
    candidates are enumerated instead of relying on LP feasibility tolerances.
    """
    safe = np.flatnonzero(U <= delta + _TOL)
    if len(safe) == 0:
        return None
    best = np.zeros(len(u))
    best[safe[np.argmax(u[safe])]] = 1.0
    for i in safe:
        for j in np.flatnonzero(U > delta + _TOL):
            t = float(np.clip((delta - U[i]) / (U[j] - U[i]), 0, 1))
            if (1 - t) * u[i] + t * u[j] > best @ u:
                best = np.zeros(len(u))
                best[i], best[j] = 1 - t, t
    return best
