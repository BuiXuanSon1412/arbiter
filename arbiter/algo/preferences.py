"""Preference sampling during training, shared by ARBITER and the learned baselines."""

from __future__ import annotations

import numpy as np


def draw_preferences(
    rng: np.random.Generator, n: int, gain: np.ndarray, gain_fraction: float
) -> np.ndarray:
    """`n` preferences: each is `gain` with probability `gain_fraction`, else Dirichlet(1).

    README 5.1 draws from Dirichlet(1) only, which almost never produces the gain-only case
    once there are several objectives.
    """
    omega = rng.dirichlet(np.ones(len(gain)), size=n)
    if gain_fraction > 0:
        omega[rng.random(n) < gain_fraction] = gain
    return omega
