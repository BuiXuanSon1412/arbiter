"""Closed-form expansion of a formula in interaction features."""

from __future__ import annotations

import numpy as np

from arbiter.logic.canonical import truth_table
from arbiter.logic.formula import Formula


def mobius(F: Formula, d: int) -> dict[frozenset[int], int]:
    """Nonzero coefficients alpha_S with F(e) = sum_S alpha_S prod_{i in S} e_i."""
    coef = truth_table(F, d).astype(np.int64)
    for i in range(d):
        view = coef.reshape(-1, 2, 2**i)
        view[:, 1, :] -= view[:, 0, :]
    return {
        frozenset(i for i in range(d) if mask >> i & 1): int(coef[mask])
        for mask in np.flatnonzero(coef).tolist()
    }
