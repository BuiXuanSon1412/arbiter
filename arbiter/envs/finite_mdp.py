"""Finite MO-MDPs with exact evaluation on the budget-augmented state.

A policy is a callable (t, s, C) -> action probabilities, where C has one slack
vector per query, shape (n_queries, d).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from arbiter.envs.wrappers import failed, update_slack
from arbiter.logic.formula import Query
from arbiter.risk.features import Subset, feature_matrix

Policy = Callable[[int, int, np.ndarray], np.ndarray]
Key = tuple[int, int, bytes]


@dataclass(frozen=True)
class Outcome:
    prob: float
    next_state: int
    reward: tuple[float, ...]
    done: bool = False


@dataclass(frozen=True)
class FiniteMDP:
    """`outcomes[s][a]` lists the possible results of action a in state s."""

    initial: tuple[float, ...]
    outcomes: tuple[tuple[tuple[Outcome, ...], ...], ...]
    d: int
    horizon: int
    gamma: float = 1.0

    @property
    def n_states(self) -> int:
        return len(self.outcomes)

    @property
    def n_actions(self) -> int:
        return len(self.outcomes[0])

    def arrays(self) -> MDPArrays:
        """Padded arrays for vectorized simulation; padding has probability zero."""
        width = max(len(o) for row in self.outcomes for o in row)
        shape = (self.n_states, self.n_actions, width)
        prob, reward = np.zeros(shape), np.zeros((*shape, self.d))
        next_state, done = np.zeros(shape, dtype=np.int64), np.zeros(shape, dtype=bool)
        for s, row in enumerate(self.outcomes):
            for a, outcomes in enumerate(row):
                for k, o in enumerate(outcomes):
                    prob[s, a, k], reward[s, a, k] = o.prob, o.reward
                    next_state[s, a, k], done[s, a, k] = o.next_state, o.done
        return MDPArrays(
            np.array(self.initial), prob, next_state, reward, done, self.horizon, self.gamma
        )


@dataclass(frozen=True)
class MDPArrays:
    """`prob`, `next_state`, `done` are (S, A, K); `reward` is (S, A, K, d)."""

    initial: np.ndarray
    prob: np.ndarray
    next_state: np.ndarray
    reward: np.ndarray
    done: np.ndarray
    horizon: int
    gamma: float


def state_key(t: int, s: int, C: np.ndarray) -> Key:
    """Hashable augmented state. Adding 0.0 turns -0.0 into 0.0."""
    return t, s, (np.round(C, 9) + 0.0).tobytes()


def moment_recursion(
    mdp: FiniteMDP,
    policy: Policy,
    budgets: Sequence[np.ndarray],
    basis: list[Subset],
    query: int = 0,
) -> tuple[np.ndarray, dict[Key, np.ndarray]]:
    """Exact m_S by the undiscounted backward recursion, for one query's slack.

    Returns the initial-state moments and the table {augmented state: m[a, S]}.
    """
    table: dict[Key, np.ndarray] = {}

    def value(t: int, s: int, C: np.ndarray) -> np.ndarray:
        key = state_key(t, s, C)
        if key not in table:
            m = np.zeros((mdp.n_actions, len(basis)))
            for a in range(mdp.n_actions):
                for o in mdp.outcomes[s][a]:
                    C2 = update_slack(C, o.reward, t, mdp.gamma)
                    if o.done or t + 1 == mdp.horizon:
                        target = feature_matrix(failed(C2[query])[None], basis)[0]
                    else:
                        target = value(t + 1, o.next_state, C2)
                    m[a] += o.prob * target
            table[key] = m
        return policy(t, s, C) @ table[key]

    C0 = np.array(budgets, dtype=float)
    initial = sum(p * value(0, s, C0) for s, p in enumerate(mdp.initial) if p > 0)
    return initial, table


def terminal_law(
    mdp: FiniteMDP, policy: Policy, budgets: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Exact law of the return under `policy`: (atoms of shape (n, d), probabilities)."""
    C0 = np.array(budgets, dtype=float)
    frontier = {state_key(0, s, C0): (s, C0, p) for s, p in enumerate(mdp.initial) if p > 0}
    final: dict[bytes, tuple[np.ndarray, float]] = {}
    for t in range(mdp.horizon):
        following: dict[Key, tuple[int, np.ndarray, float]] = {}
        for s, C, mass in frontier.values():
            for a, pa in enumerate(policy(t, s, C)):
                for o in mdp.outcomes[s][a]:
                    p = mass * pa * o.prob
                    if p == 0:
                        continue
                    C2 = update_slack(C, o.reward, t, mdp.gamma)
                    if o.done or t + 1 == mdp.horizon:
                        Z = C0[0] - C2[0]
                        key = (np.round(Z, 9) + 0.0).tobytes()
                        final[key] = (Z, final.get(key, (Z, 0.0))[1] + p)
                    else:
                        key = state_key(t + 1, o.next_state, C2)
                        following[key] = (o.next_state, C2, following.get(key, (0, 0, 0.0))[2] + p)
        frontier = following
    atoms, probs = zip(*final.values(), strict=True)
    return np.array(atoms), np.array(probs)


def occupancy_lp(mdp: FiniteMDP, queries: Sequence[Query], omega: Sequence[float]) -> float | None:
    """Exact optimum of max E[omega.Z] s.t. every query, or None if infeasible."""
    C0 = np.array([q.b for q in queries], dtype=float)
    index: dict[Key, int] = {}
    states: list[tuple[int, int, np.ndarray]] = []

    def visit(t: int, s: int, C: np.ndarray) -> int:
        key = state_key(t, s, C)
        if key not in index:
            index[key] = len(states)
            states.append((t, s, C))
        return index[key]

    start = {visit(0, s, C0): p for s, p in enumerate(mdp.initial) if p > 0}
    flows, rewards, risks = [], [], []  # one entry per variable y(x, a)
    i = 0
    while i < len(states):
        t, s, C = states[i]
        for a in range(mdp.n_actions):
            flow, reward, risk = {i: 1.0}, 0.0, np.zeros(len(queries))
            for o in mdp.outcomes[s][a]:
                C2 = update_slack(C, o.reward, t, mdp.gamma)
                reward += o.prob * mdp.gamma**t * float(np.dot(omega, o.reward))
                if o.done or t + 1 == mdp.horizon:
                    bits = failed(C2).astype(np.int8)
                    risk += o.prob * np.array(
                        [q.F.evaluate(bits[j]) for j, q in enumerate(queries)]
                    )
                else:
                    j = visit(t + 1, o.next_state, C2)
                    flow[j] = flow.get(j, 0.0) - o.prob
            flows.append(flow)
            rewards.append(reward)
            risks.append(risk)
        i += 1

    A_eq = np.zeros((len(states), len(flows)))
    for column, flow in enumerate(flows):
        for row, value in flow.items():
            A_eq[row, column] = value
    res = linprog(
        -np.array(rewards),
        A_ub=np.array(risks).T,
        b_ub=[q.delta for q in queries],
        A_eq=A_eq,
        b_eq=[start.get(j, 0.0) for j in range(len(states))],
        bounds=(0, None),
        method="highs",
    )
    if res.status == 2:
        return None
    if res.status != 0:
        raise RuntimeError(f"occupancy LP failed: {res.message}")
    return float(-res.fun)
