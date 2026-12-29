"""Exact limits over all policies, by backward induction: the smallest failure probability,
and the largest gain within a failure limit.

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


def max_return_within(
    mdp: MDPArrays, tables: np.ndarray, b: np.ndarray, deltas: np.ndarray
) -> np.ndarray:
    """max over policies of E[gain] subject to P(F) <= delta, per query; NaN if none can.

    Arguments as in `min_failure_probability`; the gain is objective n. The maximum is over
    all policies, randomized ones included. It is found on the frontier of (P(F), E[gain]):
    two policies on either side of delta give a slope, and the best policy for that slope
    either replaces one of them or shows that their mixture is optimal.
    """
    tables, b = np.asarray(tables, dtype=float), np.asarray(b, dtype=float)
    deltas = np.asarray(deltas, dtype=float)
    low_p, low_g = _best_policy(mdp, tables, b, np.full(len(b), 1e7))
    high_p, high_g = _best_policy(mdp, tables, b, np.zeros(len(b)))
    value = np.full(len(b), np.nan)
    feasible = low_p <= deltas + 1e-9
    free = feasible & (high_p <= deltas + 1e-9)
    value[free] = high_g[free]
    open_ = feasible & ~free
    for _ in range(100):
        if not open_.any():
            return value
        gap = np.where(open_, high_p - low_p, 1.0)
        slope = np.where(open_, (high_g - low_g) / gap, 0.0)
        p, g = _best_policy(mdp, tables, b, slope)
        done = open_ & (g - slope * p <= low_g - slope * low_p + 1e-9)
        value[done] = (low_g + slope * (deltas - low_p))[done]
        open_ = open_ & ~done
        below = open_ & (p <= deltas)
        above = open_ & (p > deltas)
        low_p, low_g = np.where(below, p, low_p), np.where(below, g, low_g)
        high_p, high_g = np.where(above, p, high_p), np.where(above, g, high_g)
    raise RuntimeError("the frontier search did not finish")


def _best_policy(
    mdp: MDPArrays, tables: np.ndarray, b: np.ndarray, slope: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(P(F), E[gain]) of a policy maximizing E[gain] - slope * P(F), per query."""
    n, query = b.shape[1], np.arange(len(b))
    reward, gain = mdp.reward[..., :n].astype(int), mdp.reward[..., n]
    cap = int(np.floor(b.max() + TIE_TOL)) + 1
    counts = np.array(list(itertools.product(range(cap + 1), repeat=n)))
    place = (cap + 1) ** np.arange(n - 1, -1, -1)
    pattern = (counts[:, None, :] <= b[None] + TIE_TOL) @ (1 << np.arange(n))
    n_states, n_actions, n_outcomes = mdp.prob.shape
    risk = np.repeat(tables[query, pattern][None], n_states, axis=0)  # (S, C, Q)
    value = np.zeros_like(risk)
    for _ in range(mdp.horizon):
        next_risk, next_value = np.empty_like(risk), np.empty_like(value)
        for s in range(n_states):
            score = np.full(risk.shape[1:], -np.inf)
            for a in range(n_actions):
                p_a, g_a = np.zeros(risk.shape[1:]), np.zeros(risk.shape[1:])
                for k in range(n_outcomes):
                    p = mdp.prob[s, a, k]
                    if p == 0:
                        continue
                    after = np.minimum(counts + reward[s, a, k], cap) @ place
                    s2 = mdp.next_state[s, a, k]
                    if mdp.done[s, a, k]:  # an absorbing outcome keeps its counts
                        p_a += p * tables[query, pattern[after]]
                        g_a += p * gain[s, a, k]
                    else:
                        p_a += p * risk[s2, after]
                        g_a += p * (gain[s, a, k] + value[s2, after])
                better = g_a - slope * p_a > score
                score = np.where(better, g_a - slope * p_a, score)
                next_risk[s] = p_a if a == 0 else np.where(better, p_a, next_risk[s])
                next_value[s] = g_a if a == 0 else np.where(better, g_a, next_value[s])
        risk, value = next_risk, next_value
    return mdp.initial @ risk[:, 0, :], mdp.initial @ value[:, 0, :]
