"""Episode sampling for finite MDPs, with a separate random stream per purpose."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from arbiter.envs.finite_mdp import FiniteMDP, MDPArrays, Policy, state_key
from arbiter.envs.wrappers import update_slack

# Certification episodes must never share a stream with training.
STREAMS = {"train": 0, "certify": 1, "val": 2, "test": 3}


def stream_rng(stream: str, seed: int, *extra: int) -> np.random.Generator:
    return np.random.default_rng([STREAMS[stream], seed, *extra])


def sample_returns(
    mdp: FiniteMDP,
    policy: Policy,
    budgets: Sequence[np.ndarray],
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Returns of n independent episodes, shape (n, d), in no particular order.

    Episodes in the same augmented state are drawn together from one multinomial.
    """
    C0 = np.array(budgets, dtype=float)
    frontier: dict = {}
    for s, count in enumerate(rng.multinomial(n, mdp.initial)):
        if count:
            frontier[state_key(0, s, C0)] = (s, C0, int(count))
    atoms, counts = [], []
    for t in range(mdp.horizon):
        following: dict = {}
        for s, C, count in frontier.values():
            branches, probs = [], []
            for a, pa in enumerate(policy(t, s, C)):
                for o in mdp.outcomes[s][a]:
                    branches.append(o)
                    probs.append(pa * o.prob)
            drawn = rng.multinomial(count, np.array(probs) / np.sum(probs))
            for o, k in zip(branches, drawn, strict=True):
                if not k:
                    continue
                C2 = update_slack(C, o.reward, t, mdp.gamma)
                if o.done or t + 1 == mdp.horizon:
                    atoms.append(C0[0] - C2[0])
                    counts.append(k)
                else:
                    key = state_key(t + 1, o.next_state, C2)
                    previous = following.get(key, (0, 0, 0))[2]
                    following[key] = (o.next_state, C2, previous + int(k))
        frontier = following
    return np.repeat(np.array(atoms), counts, axis=0)


BatchPolicy = Callable[[int, np.ndarray, np.ndarray], np.ndarray]


def unique_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`np.unique(x, axis=0, return_inverse=True)`, by hashing one column at a time."""
    codes = np.zeros(len(x), dtype=np.int64)
    for column in x.T:
        inverse, values = pd.factorize(column, sort=True)
        codes, _ = pd.factorize(codes * len(values) + inverse, sort=True)  # stays below len(x)
    first = np.empty(codes.max() + 1, dtype=np.int64)
    first[codes[::-1]] = np.arange(len(x))[::-1]
    return x[first], codes


def exact_return_law(
    mdp: MDPArrays, policy: BatchPolicy, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact law of the return, calling `policy(t, states, slack) -> (n, A)` once per step."""
    b = np.asarray(b, dtype=float)
    states = np.flatnonzero(mdp.initial > 0)
    slack = np.tile(b, (len(states), 1))
    mass = mdp.initial[states]
    final_Z, final_p = [], []
    for t in range(mdp.horizon):
        probs = policy(t, states, slack)
        joint = mass[:, None, None] * probs[:, :, None] * mdp.prob[states]
        i, a, k = np.nonzero(joint)
        s, p = states[i], joint[i, a, k]
        slack2 = slack[i] - mdp.gamma**t * mdp.reward[s, a, k]
        ends = mdp.done[s, a, k] | (t + 1 == mdp.horizon)
        final_Z.append(b - slack2[ends])
        final_p.append(p[ends])
        keys = np.column_stack([mdp.next_state[s, a, k][~ends], np.round(slack2[~ends], 9) + 0.0])
        if not len(keys):
            break
        merged, inverse = unique_rows(keys)
        states, slack = merged[:, 0].astype(np.int64), merged[:, 1:]
        mass = np.bincount(inverse, weights=p[~ends])
    Z, inverse = unique_rows(np.round(np.vstack(final_Z), 9) + 0.0)
    return Z, np.bincount(inverse, weights=np.concatenate(final_p))
