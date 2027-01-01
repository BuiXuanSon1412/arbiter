"""Reward against broken limits: one trained policy, told stricter or looser limits.

The policies observe the state, the time and the task slacks, not the gain collected. So the
exact evaluation only needs the tree of (state, task totals), with the expected gain summed
along the way. It is the same for every policy, query and setting.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from arbiter.envs.finite_mdp import MDPArrays
from arbiter.envs.wrappers import failed
from arbiter.eval.rollout import unique_rows
from arbiter.logic.formula import Query


class TaskTree:
    def __init__(self, mdp: MDPArrays, n_tasks: int, gain: np.ndarray) -> None:
        if mdp.gamma != 1:
            raise ValueError("needs gamma = 1")
        self.n_tasks, self.d = n_tasks, mdp.reward.shape[-1]
        if np.any(gain[:n_tasks]):
            raise ValueError("the gain must not weigh a task objective")
        states = np.flatnonzero(mdp.initial > 0)
        counts = np.zeros((len(states), n_tasks))
        self.initial = mdp.initial[states]
        self.steps = []
        for t in range(mdp.horizon):
            node, a, k = np.nonzero(mdp.prob[states])
            s = states[node]
            after = counts[node] + mdp.reward[s, a, k, :n_tasks]
            ends = mdp.done[s, a, k] | (t + 1 == mdp.horizon)
            keys = np.column_stack([mdp.next_state[s, a, k][~ends], after[~ends]])
            child = np.zeros(len(node), dtype=np.int64)
            following = (np.zeros(0, dtype=np.int64), np.zeros((0, n_tasks)))
            if len(keys):
                merged, child[~ends] = unique_rows(keys)
                following = (merged[:, 0].astype(np.int64), merged[:, 1:])
            self.steps.append(
                {
                    "states": states,
                    "counts": counts,
                    "edge": (node, a, k),
                    "p": mdp.prob[s, a, k],
                    "gain": mdp.reward[s, a, k] @ gain,
                    "ends": ends,
                    "child": child,
                    "final": after[ends],
                }
            )
            states, counts = following
            if not len(states):
                break


def actor_probs(model, query: Query, deltas, t: int, states, slack, *, greedy: bool):
    """Action probabilities (settings, nodes, actions), one setting per told limit."""
    n, k = len(states), len(deltas)
    with torch.no_grad():
        embedding = model.encoder(query.F, model._tensor(slack))
        x = model._features(
            np.tile(states, k),
            np.tile(slack, (k, 1)),
            np.full(n * k, t),
            np.tile(model.gain, (n * k, 1)),
            embedding.repeat(k, 1),
            np.repeat(deltas, n),
        )
        logits = model.actor(x).view(k, n, model.n_actions)
        if greedy:
            return np.eye(model.n_actions)[logits.argmax(-1).cpu().numpy()]
        probs = torch.softmax(logits.double(), dim=-1).cpu().numpy()
    return probs / probs.sum(-1, keepdims=True)


def evaluate_settings(
    model, tree: TaskTree, query: Query, deltas: Sequence[float], *, greedy: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Exact P(F) and expected gain of the actor told each of `deltas`, for one query."""
    k = len(deltas)
    b = np.asarray(query.b, dtype=float)
    mass = np.tile(tree.initial, (k, 1))
    risk, reward = np.zeros(k), np.zeros(k)
    for t, step in enumerate(tree.steps):
        slack = np.tile(b, (len(step["states"]), 1))
        slack[:, : tree.n_tasks] -= step["counts"]
        probs = actor_probs(model, query, deltas, t, step["states"], slack, greedy=greedy)
        node, a, _ = step["edge"]
        flow = mass[:, node] * probs[:, node, a] * step["p"]
        reward += flow @ step["gain"]
        ends = step["ends"]
        if ends.any():
            final = np.tile(b, (len(step["final"]), 1))
            final[:, : tree.n_tasks] -= step["final"]
            bits = np.zeros((len(final), tree.d), dtype=int)
            bits[:, : tree.n_tasks] = failed(final[:, : tree.n_tasks])
            risk += flow[:, ends] @ query.F.evaluate(bits)
        if t + 1 == len(tree.steps):
            break
        size = len(tree.steps[t + 1]["states"])
        child = step["child"][~ends]
        mass = np.stack([np.bincount(child, weights=f[~ends], minlength=size) for f in flow])
    return risk, reward


def best_reward(share: np.ndarray, reward: np.ndarray, target: float) -> float:
    """Largest reward with at most `target` rules broken, mixing settings across rules.

    Giving a fraction of the rules one setting and the rest another mixes both numbers
    linearly, so one or two settings suffice. NaN if no setting is strict enough.
    """
    share, reward = np.asarray(share, float), np.asarray(reward, float)
    low, high = share <= target + 1e-12, share > target + 1e-12
    if not low.any():
        return float("nan")
    best = reward[low].max()
    for i in np.flatnonzero(low):
        for j in np.flatnonzero(high):
            weight = (target - share[i]) / (share[j] - share[i])
            best = max(best, (1 - weight) * reward[i] + weight * reward[j])
    return float(best)
