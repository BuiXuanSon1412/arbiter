import itertools

import numpy as np

from arbiter.logic.formula import And, Atom, Formula, KofN, Or


def random_formula(rng: np.random.Generator, d: int, depth: int = 3) -> Formula:
    if depth == 0 or rng.random() < 0.25:
        return Atom(int(rng.integers(d)))
    n = int(rng.integers(2, 4))
    args = [random_formula(rng, d, depth - 1) for _ in range(n)]
    kind = int(rng.integers(3))
    if kind == 0:
        return And(*args)
    if kind == 1:
        return Or(*args)
    return KofN(int(rng.integers(1, n + 1)), *args)


def cube(d: int) -> np.ndarray:
    """All points of {0,1}^d; bit i of the row index is e_i."""
    return (np.arange(2**d)[:, None] >> np.arange(d)) & 1


def subsets(d: int, order: int) -> list[frozenset[int]]:
    return [frozenset(c) for k in range(order + 1) for c in itertools.combinations(range(d), k)]


def moments(law: np.ndarray, basis: list[frozenset[int]], d: int) -> dict[frozenset[int], float]:
    points = cube(d)
    return {S: float(law @ points[:, sorted(S)].all(axis=1)) for S in basis}
