"""Episode sampling for finite MDPs, with a separate random stream per purpose."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from arbiter.envs.finite_mdp import FiniteMDP, Policy, state_key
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
