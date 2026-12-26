"""Certified mode for frozen batch policies (README section 5.3)."""

import numpy as np
import pytest

from arbiter.algo.library import bank_from_returns, sample_library
from arbiter.envs.corr_mdp import corr_mdp
from arbiter.envs.parity import parity_bandit
from arbiter.eval.rollout import exact_return_law
from arbiter.logic.formula import And, Atom, Query
from arbiter.risk.certificate import certify, hoeffding_radius

B = (0.5, 0.5, 0.5, 0.5)
TRIPLE = And(Atom(0), Atom(1), Atom(2))


def fixed(action, n_actions=3):
    return lambda t, states, slack: np.tile(np.eye(n_actions)[action], (len(states), 1))


def parity_library(seed, n=100_000):
    mdp = parity_bandit().arrays()
    return sample_library(mdp, [(fixed(a), np.array(B)) for a in range(3)], n, seed)


def test_episodes_are_reproducible_and_change_with_the_seed():
    first, again, other = (parity_library(s, n=1000) for s in (0, 0, 1))
    assert [Z.shape for Z in first] == [(1000, 4)] * 3
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(first[0], other[0])


def test_each_policy_is_sampled_from_its_own_exact_law():
    mdp = corr_mdp(rho=0.5, kappa=0.5).arrays()
    b = np.array([0.5, 0.5, 2.5, 0.0])
    Z, p = exact_return_law(mdp, fixed(0), b)
    sampled = sample_library(mdp, [(fixed(0), b)], 200_000, seed=0)[0]
    np.testing.assert_allclose(sampled.mean(axis=0), p @ Z, atol=0.01)


def test_the_bank_covers_only_event_objectives_and_certifies_parity():
    returns = parity_library(seed=0)
    # Objective 3 is the gain: it has no events, so it must not widen the union bound.
    bank, utility = bank_from_returns(returns, [(0.5,)] * 3, order=3)
    assert bank.d == 3
    eta = hoeffding_radius(d=3, order=3, grid_size=1, n_policies=3, zeta=0.05, n_episodes=100_000)
    utilities = utility(np.array([0.0, 0.0, 0.0, 1.0]))
    np.testing.assert_allclose(utilities, [0.5, 1.0, 0.0], atol=0.01)
    deployment = certify(bank, eta, TRIPLE, B[:3], 0.05, utilities)
    assert 0.5 < deployment.value <= 0.6  # README 8.3: 0.6 with exact moments
    assert deployment.weights @ np.array([0.0, 0.25, 0.0]) <= 0.05


def test_formulas_may_not_refer_to_an_objective_without_events():
    bank, utility = bank_from_returns(parity_library(seed=0, n=100), [(0.5,)] * 3, order=2)
    with pytest.raises(ValueError):
        certify(bank, 0.0, Query(Atom(3), B, 0.1).F, B[:3], 0.1, utility(np.ones(4) / 4))
