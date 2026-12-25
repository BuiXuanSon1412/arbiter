"""README section 8.1."""

import numpy as np
import pytest

from arbiter.logic.formula import And, Atom, KofN, Or
from arbiter.logic.mobius import mobius
from conftest import cube, random_formula

A0, A1, A2, A3 = (Atom(i) for i in range(4))


def fs(*groups):
    return [frozenset(int(c) for c in g) for g in groups]


@pytest.mark.parametrize(
    ("F", "d", "expected"),
    [
        (
            KofN(2, A0, A1, A2),
            3,
            dict(zip(fs("01", "02", "12", "012"), [1, 1, 1, -2], strict=True)),
        ),
        (
            Or(A0, A1, A2),
            3,
            dict(
                zip(
                    fs("0", "1", "2", "01", "02", "12", "012"),
                    [1, 1, 1, -1, -1, -1, 1],
                    strict=True,
                )
            ),
        ),
        (
            Or(And(A0, A1), And(A2, A3)),
            4,
            dict(zip(fs("01", "23", "0123"), [1, 1, -1], strict=True)),
        ),
        (And(A0, Or(A1, A2)), 3, dict(zip(fs("01", "02", "012"), [1, 1, -1], strict=True))),
    ],
)
def test_exact_coefficients(F, d, expected):
    assert mobius(F, d) == expected


def test_expansion_reconstructs_random_formulas():
    rng = np.random.default_rng(0)
    for _ in range(300):
        d = int(rng.integers(1, 7))
        F = random_formula(rng, d)
        points = cube(d)
        total = np.zeros(2**d, dtype=int)
        for S, a in mobius(F, d).items():
            total += a * points[:, sorted(S)].all(axis=1)
        np.testing.assert_array_equal(total, F.evaluate(points))
