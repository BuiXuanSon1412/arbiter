"""Exact smallest failure probability over all policies, by backward induction.

For finite MDPs with gamma = 1 and non-negative integer task rewards, such as CorrMDP. The
augmented state is (s, successes per task), with successes capped where they stop mattering.
"""

from __future__ import annotations

import itertools

import numpy as np

from arbiter.envs.finite_mdp import MDPArrays
from arbiter.risk.features import TIE_TOL


def min_failure_probability(mdp: MDPArrays, tables: np.ndarray, b: np.ndarray) -> np.ndarray:
    """min over policies of P(F) for queries q, from the initial distribution.

    `tables` (Q, 2^n) holds the formulas, bit i of the column for task i, and `b` (Q, n)
    the thresholds of the first n objectives. Task i fails if its total is at most b[q, i].
    """
    tables, b = np.asarray(tables, dtype=float), np.asarray(b, dtype=float)
    n = b.shape[1]
    reward = mdp.reward[..., :n]
    if mdp.gamma != 1 or np.any(reward < 0) or np.any(reward != np.round(reward)):
        raise ValueError("needs gamma = 1 and non-negative integer task rewards")
    cap = int(np.floor(b.max() + TIE_TOL)) + 1  # this many successes never fails
    counts = np.array(list(itertools.product(range(cap + 1), repeat=n)))
    place = (cap + 1) ** np.arange(n - 1, -1, -1)
    failed = counts[:, None, :] <= b[None] + TIE_TOL  # (states, Q, n)
    pattern = failed @ (1 << np.arange(n))
    n_states, n_actions, n_outcomes = mdp.prob.shape
    value = np.repeat(tables[np.arange(len(b)), pattern][None], n_states, axis=0)  # (S, C, Q)
    reward = reward.astype(int)
    for _ in range(mdp.horizon):
        following = np.empty_like(value)
        for s in range(n_states):
            best = np.full(value.shape[1:], np.inf)
            for a in range(n_actions):
                total = np.zeros(value.shape[1:])
                for k in range(n_outcomes):
                    p = mdp.prob[s, a, k]
                    if p == 0:
                        continue
                    after = np.minimum(counts + reward[s, a, k], cap) @ place
                    # An absorbing outcome keeps its counts to the end.
                    ahead = (
                        tables[np.arange(len(b)), pattern[after]]
                        if mdp.done[s, a, k]
                        else value[mdp.next_state[s, a, k], after]
                    )
                    total += p * ahead
                best = np.minimum(best, total)
            following[s] = best
        value = following
    return mdp.initial @ value[:, 0, :]
