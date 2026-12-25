import numpy as np
import pytest

from arbiter.logic.canonical import canonical_key, truth_table
from arbiter.logic.formula import And, Atom, KofN, Or
from conftest import cube, random_formula


def test_evaluate_batched():
    F = Or(And(Atom(0), Atom(1)), Atom(2))
    e = np.array([[[0, 0, 0], [1, 1, 0]], [[1, 0, 0], [0, 0, 1]]])
    np.testing.assert_array_equal(F.evaluate(e), [[0, 1], [0, 1]])


def test_truth_table_indexing():
    np.testing.assert_array_equal(truth_table(Atom(1), 2), [0, 0, 1, 1])


def test_variables_are_essential():
    assert Or(Atom(0), And(Atom(0), Atom(1))).variables() == frozenset({0})


@pytest.mark.parametrize("k", [0, 3])
def test_k_out_of_range_rejected(k):
    # k = 0 would break F(0) = 0.
    with pytest.raises(ValueError):
        KofN(k, Atom(0), Atom(1))


def test_empty_node_rejected():
    with pytest.raises(ValueError):
        And()


def test_random_formulas_are_monotone_and_zero_at_origin():
    rng = np.random.default_rng(1)
    for _ in range(100):
        t = truth_table(random_formula(rng, 5), 5)
        assert t[0] == 0
        for i in range(5):
            low = cube(5)[:, i] == 0
            assert np.all(t[low] <= t[np.flatnonzero(low) + 2**i])


def test_canonical_key_ignores_relabeling_and_redundancy():
    assert canonical_key(And(Atom(0), Or(Atom(1), Atom(2)))) == canonical_key(
        And(Atom(7), Or(Atom(3), Atom(5)))
    )
    assert canonical_key(Or(Atom(0), And(Atom(0), Atom(1)))) == canonical_key(Atom(4))
    assert canonical_key(KofN(2, Atom(0), Atom(1))) == canonical_key(And(Atom(1), Atom(0)))
    assert canonical_key(And(Atom(0), Atom(1))) != canonical_key(Or(Atom(0), Atom(1)))


def test_canonical_key_above_eight_variables():
    def build(p):
        return Or(And(*[Atom(i) for i in p[:4]]), KofN(3, *[Atom(i) for i in p[4:]]))

    p = list(np.random.default_rng(0).permutation(10))
    assert canonical_key(build(list(range(10)))) == canonical_key(build([int(i) for i in p]))


def test_essential_variables_with_repeated_atoms_match_truth_table():
    rng = np.random.default_rng(7)
    for _ in range(200):
        F = random_formula(rng, 4)
        t = truth_table(F, 4)
        expected = {i for i in range(4) if np.any(t != t[np.arange(16) ^ (1 << i)])}
        assert F.variables() == expected
