"""Immutable monotone formula trees over failure bits."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property

import numpy as np

MAX_ENUMERATED_ATOMS = 24


def cube_points(n: int) -> np.ndarray:
    """All points of {0,1}^n as int8; bit i of the row index is coordinate i."""
    return ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(np.int8)


class Formula(ABC):
    """A monotone formula with F(0) = 0."""

    @abstractmethod
    def evaluate(self, e: np.ndarray) -> np.ndarray:
        """Evaluate on `e` of shape (..., d) in {0,1}; returns shape (...,) in {0,1}."""

    @abstractmethod
    def leaves(self) -> tuple[int, ...]:
        """Atom indices as written in the tree, with repetitions."""

    def variables(self) -> frozenset[int]:
        """Essential variables: those that change the value of F at some point."""
        return self._essential

    @cached_property
    def _essential(self) -> frozenset[int]:
        leaves = self.leaves()
        atoms = sorted(set(leaves))
        if len(atoms) == len(leaves):
            # In a read-once monotone formula with valid k, every atom is essential.
            return frozenset(atoms)
        n = len(atoms)
        if n > MAX_ENUMERATED_ATOMS:
            raise ValueError(f"cannot enumerate {n} atoms to find essential variables")
        e = np.zeros((2**n, atoms[-1] + 1), dtype=np.int8)
        e[:, atoms] = cube_points(n)
        table = self.evaluate(e).reshape((2,) * n)
        # Axis 0 of the reshaped table is the most significant bit.
        return frozenset(
            atom
            for i, atom in enumerate(atoms)
            if np.any(table.take(0, axis=n - 1 - i) != table.take(1, axis=n - 1 - i))
        )


@dataclass(frozen=True)
class Atom(Formula):
    """The failure bit of objective `index`."""

    index: int

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("atom index must be non-negative")

    def evaluate(self, e: np.ndarray) -> np.ndarray:
        return np.asarray(e)[..., self.index].astype(np.int8)

    def leaves(self) -> tuple[int, ...]:
        return (self.index,)


@dataclass(frozen=True, init=False)
class KofN(Formula):
    """True when at least `k` of the arguments are true."""

    k: int
    args: tuple[Formula, ...]

    def __init__(self, k: int, *args: Formula) -> None:
        if not 1 <= k <= len(args):
            raise ValueError(f"need 1 <= k <= n, got k={k}, n={len(args)}")
        object.__setattr__(self, "k", k)
        object.__setattr__(self, "args", args)

    def evaluate(self, e: np.ndarray) -> np.ndarray:
        count = sum(a.evaluate(e).astype(np.int32) for a in self.args)
        return (count >= self.k).astype(np.int8)

    def leaves(self) -> tuple[int, ...]:
        return tuple(i for a in self.args for i in a.leaves())


@dataclass(frozen=True)
class Query:
    """Require P(F(e) = 1) <= delta, where e_i = 1{Z_i <= b_i}."""

    F: Formula
    b: tuple[float, ...]
    delta: float


class And(KofN):
    """Conjunction."""

    def __init__(self, *args: Formula) -> None:
        super().__init__(len(args), *args)


class Or(KofN):
    """Disjunction."""

    def __init__(self, *args: Formula) -> None:
        super().__init__(1, *args)


def formula_to_dict(F: Formula) -> dict:
    """JSON form: {"atom": i} or {"k": k, "args": [...]}."""
    if isinstance(F, Atom):
        return {"atom": F.index}
    return {"k": F.k, "args": [formula_to_dict(a) for a in F.args]}


def formula_from_dict(data: dict) -> Formula:
    if "atom" in data:
        return Atom(data["atom"])
    return KofN(data["k"], *[formula_from_dict(a) for a in data["args"]])
