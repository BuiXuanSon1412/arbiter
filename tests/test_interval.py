"""README section 8.4 (interval validity, dual gradient) and section 4 details."""

import numpy as np
import pytest

from arbiter.logic.formula import And, Atom, KofN, Or
from arbiter.risk.certificate import hoeffding_radius
from arbiter.risk.interval_lp import interval
from conftest import cube, moments, random_formula, subsets


def test_joint_coverage():
    d, order, N, zeta, trials = 4, 2, 500, 0.05, 100
    rng = np.random.default_rng(3)
    basis = subsets(d, order)
    formulas = [random_formula(rng, d) for _ in range(20)]
    eta = hoeffding_radius(d=d, order=order, grid_size=1, n_policies=1, zeta=zeta, n_episodes=N)
    covered = 0
    for _ in range(trials):
        law = rng.dirichlet(np.full(2**d, 0.5))
        sample = rng.multinomial(N, law) / N
        m_hat = moments(sample, basis, d)
        ok = True
        for F in formulas:
            truth = law @ F.evaluate(cube(d))
            res = interval(F, basis, m_hat, eta, d)
            ok &= res.status == "ok" and res.L - 1e-9 <= truth <= res.U + 1e-9
        covered += ok
    assert covered / trials >= 1 - zeta


def test_dual_gradient_matches_finite_differences():
    d, eta, h = 4, 0.01, 1e-5
    rng = np.random.default_rng(4)
    basis = subsets(d, 2)
    checked = 0
    for _ in range(60):
        F = random_formula(rng, d)
        m = moments(rng.dirichlet(np.ones(2**d)), basis, d)
        base = interval(F, basis, m, eta, d)
        for S in basis[1:]:
            up = interval(F, basis, {**m, S: m[S] + h}, eta, d).U
            down = interval(F, basis, {**m, S: m[S] - h}, eta, d).U
            right, left = (up - base.U) / h, (base.U - down) / h
            if abs(right - left) > 1e-6:  # kink: the LP solution is not unique
                continue
            assert base.dual_upper[S] == pytest.approx((up - down) / (2 * h), abs=1e-5)
            checked += abs(base.dual_upper[S]) > 0.5
    assert checked >= 20  # the sign is tested on many non-zero gradients


def test_laws_attain_bounds_and_satisfy_constraints():
    d, eta = 3, 0.02
    basis = subsets(d, 2)
    m = moments(np.random.default_rng(5).dirichlet(np.ones(8)), basis, d)
    F = KofN(2, Atom(0), Atom(1), Atom(2))
    res = interval(F, basis, m, eta, d)
    for law, bound in ((res.law_upper, res.U), (res.law_lower, res.L)):
        assert law.sum() == pytest.approx(1)
        assert law @ F.evaluate(cube(d)) == pytest.approx(bound)
        for S, value in moments(law, basis, d).items():
            assert abs(value - m[S]) <= (eta if S else 0) + 1e-8


def test_empty_set_is_required():
    with pytest.raises(ValueError):
        interval(Atom(0), [frozenset({0})], {frozenset({0}): 0.5}, 0.0, 1)


def test_infeasible_moments_are_reported():
    basis = subsets(2, 2)
    m = dict(zip(basis, [1.0, 0.1, 0.1, 0.9], strict=True))
    res = interval(Atom(0), basis, m, 0.0, 2)
    assert res.status == "infeasible"
    assert np.isnan(res.U) and np.isnan(res.L)


def test_large_d_keeps_only_formula_variables():
    d = 13
    basis = subsets(d, 1)
    m = {S: 0.5 if S else 1.0 for S in basis}
    res = interval(And(Atom(2), Atom(9)), basis, m, 0.0, d)
    assert res.variables == (2, 9)
    assert (res.L, res.U) == pytest.approx((0.0, 0.5))


@pytest.mark.parametrize("name", ["AND", "OR"])
def test_column_generation_known_bounds(name):
    # Marginals only: Frechet bounds are exact.
    d, p = 16, 0.05
    atoms = [Atom(i) for i in range(d)]
    F = And(*atoms) if name == "AND" else Or(*atoms)
    basis = subsets(d, 1)
    m = {S: p if S else 1.0 for S in basis}
    res = interval(F, basis, m, 0.0, d)
    assert res.status == "ok"
    expected = (0.0, p) if name == "AND" else (p, d * p)
    assert (res.L, res.U) == pytest.approx(expected, abs=1e-7)


def test_unfinished_column_generation_gives_no_informative_bound():
    d = 15
    basis = subsets(d, 1)
    m = {S: 0.05 if S else 1.0 for S in basis}
    res = interval(And(*[Atom(i) for i in range(d)]), basis, m, 0.0, d, max_iterations=1)
    assert res.status == "unfinished"
    assert (res.L, res.U) == (0.0, 1.0)


def test_column_generation_matches_full_lp(monkeypatch):
    d = 6
    rng = np.random.default_rng(6)
    basis = subsets(d, 2)
    cases = []
    for _ in range(25):
        F = random_formula(rng, d)
        m = moments(rng.dirichlet(np.full(2**d, 0.2)), basis, d)
        cases.append((F, m, 0.01, interval(F, basis, m, 0.01, d)))
    # Independent noise on each moment makes many of these inconsistent.
    for _ in range(10):
        F = random_formula(rng, d)
        m = {S: float(rng.random()) if S else 1.0 for S in basis}
        cases.append((F, m, 0.0, interval(F, basis, m, 0.0, d)))
    monkeypatch.setattr("arbiter.risk.interval_lp.FULL_LP_MAX_VARS", 0)
    for F, m, eta, full in cases:
        columns = interval(F, basis, m, eta, d)
        assert columns.status == full.status
        if full.status == "ok":
            assert (columns.L, columns.U) == pytest.approx((full.L, full.U), abs=1e-7)
    assert {c[3].status for c in cases} == {"ok", "infeasible"}
