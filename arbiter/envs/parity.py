"""ParityBandit-v0 (README section 8.3): one step, failure bits on objectives 1-3."""

from __future__ import annotations

import numpy as np

from arbiter.envs.finite_mdp import FiniteMDP, Outcome, Policy
from arbiter.envs.wrappers import FiniteMDPEnv

ACTIONS = ("even", "odd", "safe")
_BITS = {
    "even": ("000", "011", "101", "110"),
    "odd": ("111", "100", "010", "001"),
    "safe": ("000",),
}
_GAIN = {"even": 0.5, "odd": 1.0, "safe": 0.0}


def parity_bandit() -> FiniteMDP:
    """Rewards 1 - bit on objectives 1-3 (threshold 0.5) and the gain on objective 4."""
    arms = tuple(
        tuple(
            Outcome(1 / len(_BITS[a]), 0, (*(1.0 - int(c) for c in bits), _GAIN[a]), done=True)
            for bits in _BITS[a]
        )
        for a in ACTIONS
    )
    return FiniteMDP(initial=(1.0,), outcomes=(arms,), d=4, horizon=1)


def fixed_action(name: str) -> Policy:
    probs = np.eye(len(ACTIONS))[ACTIONS.index(name)]
    return lambda t, s, C: probs


def make_env() -> FiniteMDPEnv:
    return FiniteMDPEnv(parity_bandit())
