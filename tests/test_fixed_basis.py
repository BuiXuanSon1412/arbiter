"""Baseline 7: fixed and random bases, and upper bounds for formulas a basis cannot decode."""

from dataclasses import replace
from math import comb
from pathlib import Path

import numpy as np
import pytest

from arbiter.algo.neural import NeuralArbiter, NeuralConfig
from arbiter.baselines.fixed_basis import fixed_basis, random_basis
from arbiter.envs.corr_mdp import corr_mdp
from arbiter.eval import runs
from arbiter.logic.formula import And, Atom, KofN, Or, Query
from arbiter.logic.mobius import mobius
from arbiter.risk.certificate import BankMoments, certify
from arbiter.risk.features import feature_matrix
from arbiter.risk.interval_lp import interval, upper_vertices

A, B_, C, D = (Atom(i) for i in range(4))
ROOT = Path(__file__).parents[1]
FORMULAS = [A, And(A, B_), Or(A, C), And(A, Or(B_, C)), And(A, B_, C), KofN(2, A, B_, C, D)]


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("F", FORMULAS, ids=str)
def test_vertex_bound_equals_the_interval_lp_for_consistent_moments(F, order):
    d = 4
    basis = fixed_basis(range(d), order)
    vertices, used = upper_vertices(F, basis, d)
    points = (np.arange(2**d)[:, None] >> np.arange(d)) & 1
    rng = np.random.default_rng(0)
    for _ in range(20):
        law = rng.dirichlet(np.full(2**d, 0.3))
        moments = dict(zip(basis, law @ feature_matrix(points, basis), strict=True))
        expected = interval(F, basis, moments, 0.0, d).U
        got = min(vertices @ np.array([moments[S] for S in used]))
        assert got == pytest.approx(expected, abs=1e-7)


def test_a_decodable_formula_gets_its_exact_coefficients():
    basis = fixed_basis(range(3), 3)
    vertices, used = upper_vertices(Or(A, B_), basis, 3)
    expected = mobius(Or(A, B_), 3)
    np.testing.assert_allclose(vertices, [[expected.get(S, 0) for S in used]])


def test_random_basis_keeps_singletons_and_has_the_size_of_order_two():
    basis = random_basis(range(5), 2, np.random.default_rng(0))
    assert len(basis) == len(set(basis)) == 1 + 5 + comb(5, 2)
    assert {frozenset(), *(frozenset({i}) for i in range(5))} <= set(basis)
    assert any(len(S) > 2 for S in basis)
    assert basis != random_basis(range(5), 2, np.random.default_rng(1))


@pytest.mark.parametrize("name", ["fixed_b1", "fixed_b2", "fixed_b3", "random_basis"])
def test_every_baseline_config_trains_on_formulas_its_basis_may_not_decode(name):
    cfg = runs.load_config(
        ROOT / "configs",
        ["env=corr_mdp", f"method={name}", "config.hidden=16", "config.batch_size=32"],
    )
    model = runs.build_model(cfg, ROOT / "splits")
    model.train(2)
    sizes = {"fixed_b1": 6, "fixed_b2": 16, "fixed_b3": 26, "random_basis": 16}
    assert len(model.basis) == sizes[name]
    high = Query(KofN(3, A, B_, C, D, Atom(4)), (0.5,) * 5 + (0.0,), 0.1)
    assert 0 <= model.initial_risk(np.full(6, 1 / 6), high) <= 1


def test_undecodable_risk_estimate_is_an_upper_bound_not_an_error():
    pair = Query(And(A, B_), (0.5, 0.5, 0.5, 0.0), 0.1)
    model = NeuralArbiter(
        corr_mdp().arrays(),
        [pair],
        thresholds=(0.5,),
        order=1,
        seed=0,
        config=NeuralConfig(hidden=16),
    )
    omega = np.full(4, 0.25)
    m = dict(zip(model.basis, model.initial_moments(omega, pair), strict=True))
    assert model.initial_risk(omega, pair) == pytest.approx(
        min(m[frozenset({0})], m[frozenset({1})]), abs=1e-6
    )


def test_certificate_accepts_a_basis_that_is_not_closed_under_subsets():
    rng = np.random.default_rng(0)
    bank = BankMoments.from_returns([rng.integers(0, 3, (500, 3)).astype(float)], [(0.5,)] * 3, 3)
    keep = [frozenset({0}), frozenset({1}), frozenset({2}), frozenset({0, 1, 2})]
    sparse = replace(bank, moments={S: bank.moments[S] for S in keep})
    for b in [(0.5, 0.5, 0.5), (9.0, 0.5, 0.5)]:  # the second makes event 0 certain
        full = certify(bank, 0.01, And(A, B_, C), b, 1.0, np.ones(1)).risk_bounds
        loose = certify(sparse, 0.01, And(A, B_, C), b, 1.0, np.ones(1)).risk_bounds
        assert np.all(loose >= full - 1e-9)
