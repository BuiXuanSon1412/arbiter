"""Baselines 5 (direct query critic) and 6 (return bank), README section 7.2."""

from math import log, sqrt

import numpy as np
import pytest

from arbiter.algo.neural import NeuralConfig
from arbiter.baselines.query_critic import QueryCritic
from arbiter.baselines.return_bank import ReturnBank
from arbiter.envs.parity import parity_bandit
from arbiter.eval.rollout import exact_return_law
from arbiter.logic.formula import And, Atom, KofN, Or, Query

A, B_, C = Atom(0), Atom(1), Atom(2)
PAIR, TRIPLE = And(A, B_), And(A, B_, C)
B = (0.5, 0.5, 0.5, 0.5)


def make_critic(queries, **kwargs):
    config = NeuralConfig(hidden=64, batch_size=128, rate=1e-3, **kwargs)
    return QueryCritic(parity_bandit().arrays(), queries, thresholds=(0.5,), seed=0, config=config)


def test_query_critic_has_one_output_and_the_formula_as_terminal_target():
    model = make_critic([Query(PAIR, B, 0.1)])
    slack = np.array([[0.5, 0.5, -0.5, 0.0], [0.0, -0.5, 0.5, 0.0]])  # c >= 0 means failed
    np.testing.assert_array_equal(model._terminal(PAIR, slack), [[1], [0]])
    np.testing.assert_array_equal(model._terminal(Or(A, B_), slack), [[1], [1]])
    assert model._n_outputs() == 1
    # It accepts any formula, since there is no basis to decode it.
    assert 0 <= model.initial_risk(np.full(4, 0.25), Query(KofN(2, A, B_, C), B, 0.1)) <= 1


def test_query_critic_learns_the_risk_of_a_training_formula():
    model = make_critic([Query(PAIR, B, 0.0), Query(PAIR, B, 1.0)])
    model.train(1500)
    omega = np.array([0.0, 0.0, 0.0, 1.0])
    for delta in (0.0, 1.0):
        query = Query(PAIR, B, delta)
        Z, p = exact_return_law(model.mdp, model.batch_policy(omega, query), np.array(B))
        exact = p @ np.all(Z[:, :2] <= 0.5, axis=1)
        assert model.initial_risk(omega, query) == pytest.approx(exact, abs=0.03)


# Fixed returns of the three ParityBandit actions: atoms (z, gain) and probabilities.
def action_law(bit_patterns, gain):
    Z = np.array([[1.0 - int(bit) for bit in p] + [gain] for p in bit_patterns])
    return Z, np.full(len(Z), 1 / len(Z))


LAWS = [
    action_law(("000", "011", "101", "110"), 0.5),  # even
    action_law(("111", "100", "010", "001"), 1.0),  # odd
    action_law(("000",), 0.0),  # safe
]


def test_bank_evaluates_the_formula_on_the_stored_returns_with_ties_failing():
    returns = [np.array([[0.3, 0.3], [0.3, 0.9], [0.1 + 0.2, 0.3], [0.9, 0.9]])]
    bank = ReturnBank(returns)
    np.testing.assert_allclose(bank.estimate(And(A, B_), (0.3, 0.3)), [0.5])
    np.testing.assert_allclose(bank.estimate(Or(A, B_), (0.3, 0.3)), [0.75])


def test_bank_radius_counts_policies_and_the_stated_number_of_queries():
    bank = ReturnBank([np.zeros((1000, 2))] * 3)
    expected = sqrt(log(2 * 3 * 50 / 0.05) / 2000)
    assert bank.radius(n_queries=50, zeta=0.05) == pytest.approx(expected)


def test_bank_certifies_below_the_true_optimum_and_can_refuse():
    bank = ReturnBank.from_laws(LAWS, n_episodes=100_000, seed=0)
    utilities = bank.utilities(np.array([0.0, 0.0, 0.0, 1.0]))
    query = Query(TRIPLE, B, 0.05)
    deployment = bank.certify([query], utilities, n_queries=100, zeta=0.05)
    assert 0.55 < deployment.value <= 0.6  # section 8.3, order 3: 0.6 with exact moments
    true_risk = np.array([0.0, 0.25, 0.0])
    assert deployment.weights @ true_risk <= 0.05
    assert bank.certify([Query(TRIPLE, B, 0.0)], utilities, n_queries=100, zeta=0.05).refused


def test_bank_handles_several_simultaneous_queries():
    bank = ReturnBank.from_laws(LAWS, n_episodes=100_000, seed=0)
    utilities = bank.utilities(np.array([0.0, 0.0, 0.0, 1.0]))
    queries = [Query(TRIPLE, B, 0.2), Query(PAIR, B, 0.1)]  # the pair is the tighter one
    deployment = bank.certify(queries, utilities, n_queries=100, zeta=0.05)
    assert deployment.weights @ np.array([0.25, 0.25, 0.0]) <= 0.1
