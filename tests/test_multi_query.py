"""Several simultaneous queries in certified mode (README section 7.1)."""

import numpy as np
import pytest

from arbiter.envs.finite_mdp import terminal_law
from arbiter.envs.parity import ACTIONS, fixed_action, parity_bandit
from arbiter.logic.formula import And, Atom, Query
from arbiter.risk.certificate import BankMoments, certify, certify_queries

TRIPLE = And(Atom(0), Atom(1), Atom(2))
B = (0.5,) * 4


def bank():
    laws = [terminal_law(parity_bandit(), fixed_action(a), [B]) for a in ACTIONS]
    return BankMoments.from_laws(laws, [[0.5]] * 4, 3), np.array([0.5, 1.0, 0.0])


def test_two_queries_bind_together():
    moments, u = bank()
    queries = [Query(TRIPLE, B, 0.1), Query(Atom(0), B, 0.3)]
    dep = certify_queries(moments, 0.0, queries, u)
    assert dep.value == pytest.approx(0.5, abs=1e-8)
    assert dep.risk_bounds.shape == (2, 3)
    assert np.all(dep.risk_bounds @ dep.weights <= np.array([0.1, 0.3]) + 1e-9)


def test_one_query_matches_certify():
    moments, u = bank()
    one = certify(moments, 0.01, TRIPLE, B, 0.1, u)
    many = certify_queries(moments, 0.01, [Query(TRIPLE, B, 0.1)], u)
    assert many.value == pytest.approx(one.value, abs=1e-8)


def test_jointly_infeasible_queries_refuse():
    moments, u = bank()
    queries = [Query(Atom(0), B, 0.3), Query(Atom(1), B, 0.3)]
    assert not certify_queries(moments, 0.0, queries, u).refused
    assert certify_queries(moments, 0.4, queries, u).refused
