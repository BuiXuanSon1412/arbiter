"""Interaction features phi_S(e) = prod_{i in S} e_i."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

Subset = frozenset[int]

# Returns are floating-point sums, so a mathematical tie Z_i = b_i may be off by rounding.
# Near-ties count as failures, which can only overstate risk.
TIE_TOL = 1e-9


def normalize_basis(basis: Iterable[Iterable[int]], d: int) -> list[Subset]:
    """Deduplicated basis, ordered by size. It must contain the empty set."""
    subsets = sorted({frozenset(S) for S in basis}, key=lambda S: (len(S), sorted(S)))
    if not subsets or subsets[0]:
        raise ValueError("the basis must contain the empty set")
    if any(i < 0 or i >= d for S in subsets for i in S):
        raise ValueError(f"basis uses objectives outside [0, {d})")
    return subsets


def feature_matrix(points: np.ndarray, basis: list[Subset]) -> np.ndarray:
    """Matrix of shape (len(points), len(basis)) with entries phi_S(e)."""
    return np.stack([points[:, sorted(S)].all(axis=1) for S in basis], axis=1).astype(float)
