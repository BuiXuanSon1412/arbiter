"""Tabular ARBITER and the M2 gate on ParityBandit."""

import numpy as np
import pytest

from arbiter.algo.arbiter import Spec, TabularArbiter
from arbiter.algo.dual import feasible_interval, softplus_multiplier_step
from arbiter.algo.library import exact_bank, sampled_bank
from arbiter.envs.finite_mdp import moment_recursion
from arbiter.envs.parity import ACTIONS, parity_bandit
from arbiter.logic.formula import And, Atom, Query
from arbiter.risk.certificate import certify, hoeffding_radius
from conftest import subsets
from test_dynamics import random_mdp

TRIPLE = And(Atom(0), Atom(1), Atom(2))
B = (0.5,) * 4
GRID = [[0.5]] * 4
GAIN = (0.0, 0.0, 0.0, 1.0)
SUCCESS = (1 / 3, 1 / 3, 1 / 3, 0.0)
SPECS = [
    Spec(GAIN, (Query(TRIPLE, B, 1.0),)),
    Spec(GAIN, (Query(TRIPLE, B, 0.0),)),
    Spec(SUCCESS, (Query(TRIPLE, B, 1.0),)),
]
TRUE_RISK = {"even": 0.0, "odd": 0.25, "safe": 0.0}
TABLE = {
    (2, 0.05): 0.2,
    (2, 0.10): 0.4,
    (2, 0.25): 1.0,
    (3, 0.05): 0.6,
    (3, 0.10): 0.7,
    (3, 0.25): 1.0,
}


@pytest.fixture(scope="module", params=[(order, seed) for order in (2, 3) for seed in (0, 1, 2)])
def trained(request):
    order, seed = request.param
    mdp = parity_bandit()
    learners = [
        TabularArbiter(mdp, spec, order=order, seed=seed + 10 * k) for k, spec in enumerate(SPECS)
    ]
    for learner in learners:
        learner.train(iterations=1500)
    return order, mdp, [learner.freeze() for learner in learners]


def chosen(policy):
    return ACTIONS[int(np.argmax(policy(0, 0, np.array([B]))))]


def test_library_policies(trained):
    order, _, policies = trained
    assert chosen(policies[0]) == "odd"
    assert chosen(policies[2]) == "safe"
    if order == 3:
        assert chosen(policies[1]) == "even"


@pytest.mark.parametrize("delta", [0.05, 0.10, 0.25])
def test_gate_exact_moments_reach_the_optimum(trained, delta):
    order, mdp, policies = trained
    bank, utility = exact_bank(mdp, policies, SPECS, GRID, order)
    dep = certify(bank, 0.0, TRIPLE, B, delta, utility(GAIN))
    assert dep.value == pytest.approx(TABLE[order, delta], abs=1e-8)


def test_gate_sampled_values_are_safe_and_approach_the_optimum(trained):
    order, mdp, policies = trained
    true_risk = np.array([TRUE_RISK[chosen(p)] for p in policies])
    for delta in (0.05, 0.10, 0.25):
        values = []
        for N in (2_000, 200_000):
            bank, utility = sampled_bank(mdp, policies, SPECS, GRID, order, N, seed=0)
            eta = hoeffding_radius(
                d=4, order=order, grid_size=1, n_policies=3, zeta=0.05, n_episodes=N
            )
            dep = certify(bank, eta, TRIPLE, B, delta, utility(GAIN))
            assert not dep.refused
            assert dep.weights @ true_risk <= delta
            # Utilities are Monte Carlo means, so allow their sampling error.
            assert dep.value <= TABLE[order, delta] + 0.02
            values.append(dep.value)
        assert TABLE[order, delta] - values[1] < TABLE[order, delta] - values[0] + 0.005
        assert values[1] == pytest.approx(TABLE[order, delta], abs=0.03)


def test_learned_moments_match_the_recursion_over_several_steps():
    mdp = random_mdp(2, horizon=3)
    b = (1.0, 1.0, 1.0)
    spec = Spec((1 / 3,) * 3, (Query(Atom(0), b, 1.0),))
    learner = TabularArbiter(mdp, spec, order=2, seed=0)
    learner.train(iterations=4000)
    truth, _ = moment_recursion(mdp, learner.policy, [np.array(b)], subsets(3, 2))
    np.testing.assert_allclose(learner.initial_moments(0), truth, atol=0.03)


def test_multiplier_is_softplus_and_follows_the_violation():
    theta, lam = softplus_multiplier_step(0.0, risk=0.3, delta=0.1, rate=1.0)
    assert theta == pytest.approx(0.2)
    assert lam == pytest.approx(np.log1p(np.exp(0.2)))


def test_eta_doubles_until_the_lp_is_feasible(caplog):
    basis = subsets(2, 2)
    m = dict(zip(basis, [1.0, 0.1, 0.1, 0.13], strict=True))
    result, eta = feasible_interval(Atom(0), basis, m, 2, floor=0.001)
    assert result.status == "ok"
    assert eta == pytest.approx(0.016)  # feasible from eta = 0.015
    assert "infeasible" in caplog.text
