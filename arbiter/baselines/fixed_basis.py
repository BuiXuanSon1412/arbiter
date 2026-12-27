"""Baseline 7: fixed bases B1, B2, B3 and a random basis. They run as ARBITER with that basis."""

from __future__ import annotations

import itertools
from collections.abc import Iterable

import numpy as np

from arbiter.risk.features import Subset


def fixed_basis(tasks: Iterable[int], order: int) -> list[Subset]:
    """Every subset of `tasks` of size at most `order`."""
    tasks = sorted(tasks)
    return [frozenset(c) for k in range(order + 1) for c in itertools.combinations(tasks, k)]


def random_basis(tasks: Iterable[int], order: int, rng: np.random.Generator) -> list[Subset]:
    """As large as the order-`order` basis: empty set and singletons, the rest drawn at random."""
    tasks = sorted(tasks)
    kept = fixed_basis(tasks, 1)
    pool = [S for S in fixed_basis(tasks, len(tasks)) if len(S) >= 2]
    size = len(fixed_basis(tasks, order)) - len(kept)
    drawn = sorted(rng.choice(len(pool), size, replace=False))
    return kept + [pool[i] for i in drawn]
