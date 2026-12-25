"""Transition buffer. Each entry keeps the discounted reward prefix for relabeling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Transition:
    t: int
    s: int
    a: int
    reward: np.ndarray
    next_state: int
    terminal: bool
    prefix: np.ndarray  # sum_{k<t} gamma^k r_k, so that c_t = b - prefix


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._items: list[Transition] = []
        self._next = 0

    def __len__(self) -> int:
        return len(self._items)

    def add(self, item: Transition) -> None:
        if len(self._items) < self.capacity:
            self._items.append(item)
        else:
            self._items[self._next] = item
        self._next = (self._next + 1) % self.capacity

    def sample(self, rng: np.random.Generator, n: int) -> list[Transition]:
        return [self._items[i] for i in rng.integers(len(self._items), size=n)]
