"""CorrMDP-v0 (README section 6): tabular, with adjustable dependence and fixed marginals.

Three tasks either succeed (reward 1) or not (reward 0) at each step, and objective 4
is the gain. The README leaves states, actions and the dependence mechanism open; this
definition was approved on 2026-12-26.
"""

from __future__ import annotations

import numpy as np

from arbiter.envs.finite_mdp import FiniteMDP, Outcome
from arbiter.envs.wrappers import FiniteMDPEnv

STATES = ("normal", "stressed")
ACTIONS = ("push", "balanced", "protect")
SUCCESS = (0.50, 0.70, 0.85)  # per task, in the normal state
GAIN = (2.0, 1.0, 0.0)
TO_STRESSED = (0.6, 0.3, 0.1)
STRESS_PENALTY = 0.15
HORIZON = 4


def success_law(p: float, rho: float, kappa: float) -> np.ndarray:
    """Law of the three success bits, bit i of the index for task i.

    Every task succeeds with probability p for all rho and kappa.
    `rho` in [0, 1] mixes independent tasks with one shared draw for all three.
    `kappa` in [-1, 1] then adds a parity tilt, scaled by the smallest atom so that
    probabilities stay non-negative. It changes the triple moment and no single or
    pair. A positive value makes all three failing together more likely. It has no
    effect at rho = 1, where the smallest atom is zero.
    """
    if not (0 <= rho <= 1 and -1 <= kappa <= 1):
        raise ValueError("need 0 <= rho <= 1 and -1 <= kappa <= 1")
    ones = ((np.arange(8)[:, None] >> np.arange(3)) & 1).sum(axis=1)
    law = (1 - rho) * p**ones * (1 - p) ** (3 - ones)
    law[0b111] += rho * p
    law[0b000] += rho * (1 - p)
    return law + kappa * law.min() * (-1.0) ** ones


def corr_mdp(rho: float = 0.0, kappa: float = 0.0, horizon: int = HORIZON) -> FiniteMDP:
    """Initial state uniform over normal and stressed; gamma = 1."""
    outcomes = []
    for s in range(len(STATES)):
        row = []
        for a in range(len(ACTIONS)):
            law = success_law(SUCCESS[a] - s * STRESS_PENALTY, rho, kappa)
            row.append(
                tuple(
                    Outcome(
                        float(law[x]) * q,
                        s_next,
                        (float(x & 1), float(x >> 1 & 1), float(x >> 2 & 1), GAIN[a]),
                    )
                    for x in range(8)
                    for s_next, q in enumerate((1 - TO_STRESSED[a], TO_STRESSED[a]))
                    if law[x] > 0
                )
            )
        outcomes.append(tuple(row))
    return FiniteMDP(initial=(0.5, 0.5), outcomes=tuple(outcomes), d=4, horizon=horizon)


def make_env(rho: float = 0.0, kappa: float = 0.0) -> FiniteMDPEnv:
    return FiniteMDPEnv(corr_mdp(rho, kappa))
