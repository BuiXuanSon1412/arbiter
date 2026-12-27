"""Bounds on P(F) over all laws of e whose moments lie within eta of m_hat."""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from arbiter.logic.formula import Formula, cube_points
from arbiter.risk.features import Subset, feature_matrix, normalize_basis

FULL_CUBE_MAX_D = 12  # above this, only the variables of F are kept
FULL_LP_MAX_VARS = 14  # above this, column generation is used
MAX_PRICING_VARS = 22  # pricing enumerates the cube
_TOL = 1e-9


@dataclass(frozen=True)
class IntervalResult:
    """Interval for P(F).

    `status` is "ok", "infeasible" (L and U are NaN) or "unfinished" (L = 0, U = 1).
    Laws are over {0,1}^len(variables); bit k of the index is e_{variables[k]}.
    """

    L: float
    U: float
    dual_upper: dict[Subset, float]  # dU / dm_hat_S for nonempty S
    law_upper: np.ndarray | None
    law_lower: np.ndarray | None
    status: str
    variables: tuple[int, ...]


class _Infeasible(Exception):
    pass


class _Unfinished(Exception):
    pass


def interval(
    F: Formula,
    basis: Iterable[Iterable[int]],
    m_hat: Mapping[Subset, float],
    eta: float | Mapping[Subset, float],
    d: int,
    *,
    max_iterations: int = 500,
) -> IntervalResult:
    """Lower and upper bound of P(F), with duals and the attaining laws."""
    subsets = normalize_basis(basis, d)
    if max(F.leaves()) >= d:
        raise ValueError(f"formula uses objectives outside [0, {d})")
    variables = sorted(F.variables()) if d > FULL_CUBE_MAX_D else list(range(d))
    n = len(variables)
    # Dropping constraints on other objectives can only widen the interval.
    kept = [S for S in subsets if S <= set(variables)]
    position = {v: k for k, v in enumerate(variables)}
    local = [frozenset(position[i] for i in S) for S in kept]

    nonempty = kept[1:]
    center = np.array([m_hat[S] for S in nonempty], dtype=float)
    if isinstance(eta, Mapping):
        radius = np.array([eta[S] for S in nonempty], dtype=float)
    else:
        radius = np.full(len(nonempty), float(eta))
    if not (np.all(np.isfinite(center)) and np.all(np.isfinite(radius)) and np.all(radius >= 0)):
        raise ValueError("moments must be finite and radii non-negative")
    if abs(m_hat.get(frozenset(), 1.0) - 1.0) > _TOL:
        raise ValueError("the moment of the empty set is 1 by definition")

    points = cube_points(n)
    e = np.zeros((2**n, max([*F.leaves(), *variables]) + 1), dtype=np.int8)
    e[:, variables] = points
    values = F.evaluate(e).astype(float)

    def solve(cost: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        args = (cost, points, local[1:], center - radius, center + radius)
        if n <= FULL_LP_MAX_VARS:
            return _solve_full(*args)
        if n > MAX_PRICING_VARS:
            raise _Unfinished
        return _solve_by_columns(*args, max_iterations)

    try:
        neg_upper, law_upper, gradient = solve(-values)
        lower, law_lower, _ = solve(values)
    except _Infeasible:
        nan = float("nan")
        return IntervalResult(nan, nan, {}, None, None, "infeasible", tuple(variables))
    except _Unfinished:
        return IntervalResult(0.0, 1.0, {}, None, None, "unfinished", tuple(variables))

    duals = dict.fromkeys(subsets[1:], 0.0)
    duals.update(zip(nonempty, (-gradient).tolist(), strict=True))
    return IntervalResult(
        L=float(np.clip(lower, 0, 1)),
        U=float(np.clip(-neg_upper, 0, 1)),
        dual_upper=duals,
        law_upper=law_upper,
        law_lower=law_lower,
        status="ok",
        variables=tuple(variables),
    )


def _run(cost, A_ub, b_ub, A_eq):
    res = linprog(
        cost,
        A_ub=A_ub if len(b_ub) else None,
        b_ub=b_ub if len(b_ub) else None,
        A_eq=A_eq,
        b_eq=[1.0],
        bounds=(0, None),
        method="highs",
    )
    if res.status == 2:
        raise _Infeasible
    if res.status != 0:
        raise _Unfinished
    return res


def _gradient(res, k: int) -> np.ndarray:
    """d(objective) / d(m_hat) for the k two-sided moment constraints."""
    if k == 0:
        return np.zeros(0)
    marginals = res.ineqlin.marginals
    return marginals[:k] - marginals[k:]


def _solve_full(cost, points, basis, lo, hi):
    """Minimize cost.p with one variable per point of the cube."""
    k = len(basis)
    Phi = feature_matrix(points, basis).T if k else np.zeros((0, len(points)))
    res = _run(cost, np.vstack([Phi, -Phi]), np.r_[hi, -lo], np.ones((1, len(points))))
    return res.fun, res.x, _gradient(res, k)


def _solve_by_columns(cost, points, basis, lo, hi, max_iterations):
    """The same program by column generation with exact pricing.

    Phase 1 minimizes constraint violation to find a feasible set of columns.
    A result is returned only when pricing proves that no column can improve it.
    """
    n = points.shape[1]
    k = len(basis)
    masks = [sum(1 << i for i in S) for S in basis]
    b_ub = np.r_[hi, -lo]
    columns = [0, 2**n - 1] + [1 << i for i in range(n)]
    present = set(columns)

    phase = 1
    for _ in range(max_iterations):
        Phi = feature_matrix(points[columns], basis).T
        A_ub = np.vstack([Phi, -Phi])
        m = len(columns)
        if phase == 1:
            res = _run(
                np.r_[np.zeros(m), np.ones(2 * k)],
                np.hstack([A_ub, -np.eye(2 * k)]),
                b_ub,
                np.r_[np.ones(m), np.zeros(2 * k)][None, :],
            )
            if res.fun <= _TOL:
                phase = 2
                continue
            price = np.zeros(2**n)
        else:
            res = _run(cost[columns], A_ub, b_ub, np.ones((1, m)))
            price = cost.copy()

        # Reduced costs of all 2^n columns, using a subset-sum transform of the duals.
        weight = np.zeros(2**n)
        np.add.at(weight, masks, _gradient(res, k))
        for i in range(n):
            view = weight.reshape(-1, 2, 2**i)
            view[:, 1, :] += view[:, 0, :]
        reduced = price - weight - res.eqlin.marginals[0]

        order = np.argsort(reduced)
        new = [int(c) for c in order[:200] if reduced[c] < -_TOL and int(c) not in present]
        if not new:
            if phase == 1:
                raise _Infeasible
            law = np.zeros(2**n)
            law[columns] = res.x
            return res.fun, law, _gradient(res, k)
        columns += new
        present.update(new)
    raise _Unfinished


VERTEX_MAX_VARS = 4


def upper_vertices(
    F: Formula, basis: Iterable[Iterable[int]], d: int
) -> tuple[np.ndarray, list[Subset]]:
    """All vertices of the dual of the upper bound, for repeated evaluation at eta = 0.

    Returns (V, subsets) with U(m) = min_v V[v] . m[subsets] for consistent moments m.
    Only subsets of variables(F) are used, which can only widen the bound.
    """
    variables = sorted(F.variables())
    if len(variables) > VERTEX_MAX_VARS:
        raise ValueError(f"vertex enumeration supports at most {VERTEX_MAX_VARS} variables")
    kept = [S for S in normalize_basis(basis, d) if S <= set(variables)]
    position = {v: k for k, v in enumerate(variables)}
    points = cube_points(len(variables))
    features = feature_matrix(points, [frozenset(position[i] for i in S) for S in kept])
    e = np.zeros((len(points), max([*F.leaves(), *variables]) + 1), dtype=np.int8)
    e[:, variables] = points
    values = F.evaluate(e).astype(float)

    rows = np.array(list(itertools.combinations(range(len(points)), len(kept))))
    systems = features[rows]
    regular = np.abs(np.linalg.det(systems)) > 0.5  # the matrices are integral
    solutions = np.linalg.solve(systems[regular], values[rows[regular]][..., None])[..., 0]
    feasible = np.all(solutions @ features.T >= values - _TOL, axis=1)
    return np.unique(np.round(solutions[feasible], 9) + 0.0, axis=0), kept
