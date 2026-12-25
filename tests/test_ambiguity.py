"""README section 8.2."""

import numpy as np
import pytest
from scipy.optimize import linprog

from arbiter.logic.formula import And, Atom, KofN, Or
from arbiter.risk.ambiguity import worst_case_ambiguity
from conftest import cube, random_formula, subsets

TABLE = {
    ("AND", 3): [0.6667, 0.2500, 0],
    ("AND", 5): [0.8000, 0.4444, 0.2000, 0.0625],
    ("AND", 10): [0.9000, 0.6667, 0.4286, 0.2424],
    ("AND", 20): [0.9500, 0.8182, 0.6477, 0.4782],
    ("MAJ", 3): [0.5000, 0.5000, 0],
    ("MAJ", 5): [0.6667, 0.6667, 0.3750, 0.3750],
    ("MAJ", 10): [0.8333, 0.8148, 0.6333, 0.5924],
    ("MAJ", 20): [0.9091, 0.9043, 0.7843, 0.7734],
}
CASES = [
    (name, d, r, value)
    for (family, d), row in TABLE.items()
    for r, value in enumerate(row, start=1)
    for name in ([family] if family == "MAJ" else ["AND", "OR"])
]


def make(name, d):
    atoms = [Atom(i) for i in range(d)]
    if name == "AND":
        return And(*atoms)
    if name == "OR":
        return Or(*atoms)
    return KofN(d // 2 + 1, *atoms)


def full_cube_primal_and_dual(F, basis, d):
    points = cube(d)
    f = F.evaluate(points).astype(float)
    Phi = np.stack([points[:, sorted(S)].all(axis=1) for S in basis], axis=1).astype(float)
    n, k = Phi.shape
    ones = np.ones((n, 1))
    primal = linprog(
        np.r_[np.zeros(k), 1.0],
        A_ub=np.block([[Phi, -ones], [-Phi, -ones]]),
        b_ub=np.r_[f, -f],
        bounds=[(None, None)] * k + [(0, None)],
    )
    # max mu.f  with  ||mu||_1 <= 1 and mu orthogonal to the basis; mu = plus - minus
    dual = linprog(
        np.r_[-f, f],
        A_ub=np.ones((1, 2 * n)),
        b_ub=[1.0],
        A_eq=np.hstack([Phi.T, -Phi.T]),
        b_eq=np.zeros(k),
    )
    assert primal.status == 0 and dual.status == 0
    return 2 * primal.fun, -2 * dual.fun


@pytest.mark.parametrize(("name", "d", "r", "value"), CASES)
def test_table_values(name, d, r, value):
    assert worst_case_ambiguity(make(name, d), subsets(d, r), d) == pytest.approx(value, abs=5e-4)


@pytest.mark.parametrize(("name", "d", "r", "value"), [c for c in CASES if c[1] <= 5])
def test_reduction_matches_full_cube_and_duality(name, d, r, value):
    F, basis = make(name, d), subsets(d, r)
    primal, dual = full_cube_primal_and_dual(F, basis, d)
    assert primal == pytest.approx(dual, abs=1e-8)
    assert worst_case_ambiguity(F, basis, d) == pytest.approx(primal, abs=1e-8)


def test_general_formula_and_irregular_basis_match_full_cube():
    rng = np.random.default_rng(2)
    for _ in range(40):
        F = random_formula(rng, 4)
        basis = [frozenset()] + [S for S in subsets(4, 3)[1:] if rng.random() < 0.6]
        primal, dual = full_cube_primal_and_dual(F, basis, 4)
        assert primal == pytest.approx(dual, abs=1e-8)
        assert worst_case_ambiguity(F, basis, 4) == pytest.approx(primal, abs=1e-8)
