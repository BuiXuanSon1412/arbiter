"""Truth tables and relabeling-invariant keys."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator

import numpy as np

from arbiter.logic.formula import Formula, cube_points

BRUTE_FORCE_LIMIT = 8
MAX_ORDERINGS = math.factorial(BRUTE_FORCE_LIMIT)


def truth_table(F: Formula, d: int) -> np.ndarray:
    """Values of F on {0,1}^d; bit i of the index is e_i."""
    if max(F.leaves()) >= d:
        raise ValueError(f"formula uses objectives outside [0, {d})")
    return F.evaluate(cube_points(d))


def canonical_key(F: Formula) -> str:
    """Key shared by exactly the formulas equal up to logic and relabeling."""
    variables = sorted(F.variables())
    n = len(variables)
    # Inessential atoms do not affect F, so they can be held at zero.
    e = np.zeros((2**n, max(F.leaves()) + 1), dtype=np.int8)
    e[:, variables] = cube_points(n)
    table = F.evaluate(e)

    orderings = (
        itertools.permutations(range(n)) if n <= BRUTE_FORCE_LIMIT else _class_orderings(table, n)
    )
    bits = cube_points(n).astype(np.int64)
    best = min(
        np.packbits(table[bits @ (1 << np.array(order, dtype=np.int64))]).tobytes()
        for order in orderings
    )
    return f"{n}:{best.hex()}"


def _class_orderings(table: np.ndarray, n: int) -> Iterator[tuple[int, ...]]:
    """Variable orderings up to symmetry, for n above the brute-force limit.

    Variables are sorted by a relabeling-invariant signature (number of true points
    containing the variable, per Hamming weight). Within one signature, variables
    that can be swapped without changing F are not permuted among themselves.
    """
    points = cube_points(n)
    weight = points.sum(axis=1)
    index = np.arange(2**n)

    def signature(i: int) -> tuple[int, ...]:
        return tuple(np.bincount(weight[(points[:, i] == 1) & (table == 1)], minlength=n + 1))

    def interchangeable(i: int, j: int) -> bool:
        differ = ((index >> i) ^ (index >> j)) & 1
        return bool(np.array_equal(table, table[index ^ (differ * ((1 << i) | (1 << j)))]))

    blocks: dict[tuple[int, ...], list[list[int]]] = {}
    for i in range(n):
        groups = blocks.setdefault(signature(i), [])
        for group in groups:
            if interchangeable(group[0], i):
                group.append(i)
                break
        else:
            groups.append([i])

    choices = []
    total = 1
    for key in sorted(blocks):
        groups = blocks[key]
        total *= math.factorial(sum(map(len, groups)))
        for group in groups:
            total //= math.factorial(len(group))
        if total > MAX_ORDERINGS:
            raise ValueError("too little symmetry to canonicalize this formula")
        choices.append(list(_interleavings(groups)))
    for parts in itertools.product(*choices):
        yield tuple(itertools.chain.from_iterable(parts))


def _interleavings(groups: list[list[int]]) -> Iterator[list[int]]:
    """Distinct arrangements when members of one group are indistinguishable."""
    if not any(groups):
        yield []
        return
    for g, group in enumerate(groups):
        if group:
            rest = groups[:g] + [group[1:]] + groups[g + 1 :]
            for tail in _interleavings(rest):
                yield [group[0], *tail]
