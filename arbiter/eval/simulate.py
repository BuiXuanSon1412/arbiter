"""Risk and reward by simulation, for worlds too large to evaluate exactly (README 7.3)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import beta

from arbiter.envs.finite_mdp import MDPArrays
from arbiter.envs.wrappers import failed
from arbiter.eval.rollout import BatchPolicy, unique_rows
from arbiter.eval.tradeoff import actor_probs
from arbiter.logic.formula import Query


def _draw(cdf: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Index drawn from each row of cumulative weights `cdf` with the uniform `u`."""
    return np.minimum((cdf < (u * cdf[:, -1])[:, None]).sum(1), cdf.shape[1] - 1)


def _outcomes(mdp: MDPArrays, s: np.ndarray, a: np.ndarray, u: np.ndarray) -> np.ndarray:
    """One outcome index per episode, searching the table of its (state, action)."""
    cdf = mdp.prob.cumsum(-1)
    k = np.empty(len(s), dtype=np.int64)
    for state in range(mdp.prob.shape[0]):
        for action in range(mdp.prob.shape[1]):
            chosen = (s == state) & (a == action)
            row = cdf[state, action]
            k[chosen] = np.searchsorted(row, u[chosen] * row[-1], side="right")
    return np.minimum(k, mdp.prob.shape[2] - 1)


def simulate_return_law(
    mdp: MDPArrays, policy: BatchPolicy, b: np.ndarray, episodes: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies of the return over `episodes`, in the form `exact_return_law` gives."""
    b = np.asarray(b, dtype=float)
    s = _draw(np.tile(mdp.initial.cumsum(), (episodes, 1)), rng.random(episodes))
    Z = np.zeros((episodes, len(b)))
    alive = np.arange(episodes)
    for t in range(mdp.horizon):
        merged, node = unique_rows(np.column_stack([s[alive], Z[alive]]))
        probs = policy(t, merged[:, 0].astype(np.int64), b - merged[:, 1:])
        a = _draw(probs.cumsum(1)[node], rng.random(len(alive)))
        k = _outcomes(mdp, s[alive], a, rng.random(len(alive)))
        state = s[alive]
        Z[alive] = np.round(Z[alive] + mdp.gamma**t * mdp.reward[state, a, k], 9)
        s[alive] = mdp.next_state[state, a, k]
        alive = alive[~mdp.done[state, a, k]]
        if not len(alive):
            break
    atoms, index = unique_rows(Z + 0.0)
    return atoms, np.bincount(index) / episodes


def simulate_settings(
    model,
    query: Query,
    deltas: Sequence[float],
    *,
    greedy: bool,
    episodes: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """P(F) and expected gain of the actor told each of `deltas`, from `episodes` each.

    All settings use the same random numbers, which reduces the noise between them. The
    policies see the task totals and not the gain, so episodes merge on the former.
    """
    mdp, k = model.mdp, len(deltas)
    if mdp.gamma != 1:
        raise ValueError("needs gamma = 1")
    n = len(model.tasks)
    b = np.asarray(query.b, dtype=float)
    gain = mdp.reward @ model.gain
    start = _draw(np.tile(mdp.initial.cumsum(), (episodes, 1)), rng.random(episodes))
    s = np.tile(start, (k, 1))
    counts = np.zeros((k, episodes, n))
    reward = np.zeros(k)
    for t in range(mdp.horizon):
        keys = np.column_stack([s.ravel(), counts.reshape(k * episodes, n)])
        merged, node = unique_rows(keys)
        states = merged[:, 0].astype(np.int64)
        slack = np.tile(b, (len(merged), 1))
        slack[:, :n] -= merged[:, 1:]
        probs = actor_probs(model, query, deltas, t, states, slack, greedy=greedy)
        cdf = probs.cumsum(-1)
        u_action, u_outcome = rng.random(episodes), rng.random(episodes)
        for j in range(k):
            a = _draw(cdf[j][node[j * episodes : (j + 1) * episodes]], u_action)
            state = s[j]
            outcome = _outcomes(mdp, state, a, u_outcome)
            if mdp.done[state, a, outcome].any() and t + 1 < mdp.horizon:
                raise ValueError("episodes that end early are not supported")
            reward[j] += gain[state, a, outcome].mean()
            counts[j] += mdp.reward[state, a, outcome, :n]
            s[j] = mdp.next_state[state, a, outcome]
    risk = np.empty(k)
    for j in range(k):
        bits = np.zeros((episodes, len(b)), dtype=int)
        bits[:, :n] = failed(b[:n] - counts[j])
        risk[j] = query.F.evaluate(bits).mean()
    return risk, reward


def clopper_pearson(
    count: np.ndarray, n: int, alpha: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """Exact binomial interval for `count` successes in `n` trials."""
    count = np.asarray(count, dtype=float)
    low = np.where(count > 0, beta.ppf(alpha / 2, count, n - count + 1), 0.0)
    high = np.where(count < n, beta.ppf(1 - alpha / 2, count + 1, n - count), 1.0)
    return low, high
