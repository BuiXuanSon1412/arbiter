"""Worst-case ambiguity: the largest gap in P(F) between laws with equal basis moments."""

from __future__ import annotations

from collections.abc import Iterable
from math import comb

import numpy as np
from scipy.optimize import linprog

from arbiter.logic.formula import Formula, cube_points
from arbiter.logic.mobius import mobius
from arbiter.risk.features import feature_matrix, normalize_basis

MAX_FULL_VARS = 16


def worst_case_ambiguity(F: Formula, basis: Iterable[Iterable[int]], d: int) -> float:
    """2 * min_c max_e |F(e) - sum_{S in basis} c_S phi_S(e)|, in [0, 1].

    Only the variables of F matter: setting the others to zero shows that the best
    approximation never needs a subset outside them.
    """
    subsets = normalize_basis(basis, d)
    variables = sorted(F.variables())
    n = len(variables)
    position = {v: k for k, v in enumerate(variables)}
    local = [frozenset(position[i] for i in S) for S in subsets if S <= set(variables)]

    if n > MAX_FULL_VARS and n != len(F.leaves()):
        raise ValueError(f"formula too large to tabulate ({n} variables)")
    points = cube_points(n)
    e = np.zeros((2**n, max(F.leaves()) + 1), dtype=np.int8)
    e[:, variables] = points
    values = F.evaluate(e).astype(float)

    order = max(len(S) for S in local)
    full_order = len(local) == sum(comb(n, k) for k in range(order + 1))
    weight = points.sum(axis=1)
    by_weight = np.array([values[weight == w][0] for w in range(n + 1)])
    if full_order and np.array_equal(values, by_weight[weight]):
        # Symmetric F: polynomials of degree `order` in the number of failures suffice.
        design = np.array([[comb(w, j) for j in range(order + 1)] for w in range(n + 1)], float)
        return _minimax(design, by_weight)

    if {frozenset(variables.index(i) for i in S) for S in mobius(F, d)} <= set(local):
        return 0.0
    if n > MAX_FULL_VARS:
        raise ValueError(f"{n} variables without symmetry reduction is not supported")
    return _minimax(feature_matrix(points, local), values)


def _minimax(design: np.ndarray, target: np.ndarray) -> float:
    """Twice the best uniform approximation error of `target` by the columns of `design`."""
    rows, k = design.shape
    ones = np.ones((rows, 1))
    res = linprog(
        np.r_[np.zeros(k), 1.0],
        A_ub=np.block([[design, -ones], [-design, -ones]]),
        b_ub=np.r_[target, -target],
        bounds=[(None, None)] * k + [(0, None)],
        method="highs",
    )
    if res.status != 0:
        raise RuntimeError(f"ambiguity LP failed: {res.message}")
    return float(np.clip(2 * res.fun, 0, 1))
