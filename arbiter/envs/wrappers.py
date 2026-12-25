"""Budget augmentation (README section 1) and the Gymnasium view of a finite MDP."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from arbiter.risk.features import TIE_TOL


def update_budget(b: np.ndarray, r: np.ndarray, gamma: float) -> np.ndarray:
    """b_{t+1} = (b_t - r_t) / gamma."""
    return (b - r) / gamma


def update_slack(c: np.ndarray, r: np.ndarray, t: int, gamma: float) -> np.ndarray:
    """c_{t+1} = c_t - gamma^t r_t, with c_0 = b."""
    return c - gamma**t * np.asarray(r)


def failed(c: np.ndarray) -> np.ndarray:
    """Terminal failure bits e_i = 1{c_{T,i} >= 0}; a tie is a failure."""
    return c >= -TIE_TOL


class FiniteMDPEnv(gym.Env):
    """A `FiniteMDP` as a Gymnasium environment with vector rewards."""

    def __init__(self, mdp: Any) -> None:
        self.mdp = mdp
        self.observation_space = gym.spaces.Discrete(mdp.n_states)
        self.action_space = gym.spaces.Discrete(mdp.n_actions)
        self.reward_space = gym.spaces.Box(-np.inf, np.inf, (mdp.d,), np.float64)
        self._state, self._t = 0, 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._state = int(self.np_random.choice(self.mdp.n_states, p=self.mdp.initial))
        self._t = 0
        return self._state, {}

    def step(self, action: int):
        outcomes = self.mdp.outcomes[self._state][action]
        o = outcomes[self.np_random.choice(len(outcomes), p=[o.prob for o in outcomes])]
        self._state, self._t = o.next_state, self._t + 1
        # The horizon is part of the problem, so reaching it is a true terminal.
        terminated = o.done or self._t >= self.mdp.horizon
        return self._state, np.array(o.reward, dtype=float), terminated, False, {}
