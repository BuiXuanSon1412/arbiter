"""Smallest failure probability any policy can reach, used for true feasibility."""

import itertools

import numpy as np
import pytest
from scipy.optimize import linprog

from arbiter.envs.corr_mdp import corr_mdp
from arbiter.eval.optimum import max_return_within, min_failure_probability
from arbiter.eval.rollout import exact_return_law
from arbiter.logic.formula import And, Atom, KofN, Or, cube_points


def _table(F, n):
    return F.evaluate(cube_points(n)).astype(float)


def _risk(mdp, policy, F, b):
    Z, p = exact_return_law(mdp, policy, np.array(b, dtype=float))
    return float(p @ F.evaluate((Z <= np.array(b) + 1e-9).astype(int)))


def test_matches_brute_force_over_all_deterministic_history_policies():
    mdp = corr_mdp(0.5, 0.5, horizon=2, n_tasks=1).arrays()
    F, b = Atom(0), (0.5, 99.0)
    best = 1.0
    # First action per state, then per (state, tasks done so far).
    for first in itertools.product(range(3), repeat=2):
        for second in itertools.product(range(3), repeat=4):

            def policy(t, states, slack, first=first, second=second):
                done = np.round(b[0] - slack[:, 0]).astype(int)
                a = [
                    first[s] if t == 0 else second[2 * s + c]
                    for s, c in zip(states, done, strict=True)
                ]
                return np.eye(3)[a]

            best = min(best, _risk(mdp, policy, F, b))
    value = min_failure_probability(mdp, _table(F, 1)[None], np.array([b[:1]]))
    assert value[0] == pytest.approx(best)


@pytest.mark.parametrize(
    "F", [And(Atom(0), Atom(1)), Or(Atom(0), Atom(2)), KofN(2, *map(Atom, range(3)))]
)
def test_is_a_lower_bound_for_every_policy(F):
    mdp = corr_mdp(0.5, 0.5, horizon=4, n_tasks=3).arrays()
    b = (1.5, 0.5, 2.5, 99.0)
    value = min_failure_probability(mdp, _table(F, 3)[None], np.array([b[:3]]))[0]
    rng = np.random.default_rng(0)
    for a in range(3):
        fixed = lambda t, s, c, a=a: np.tile(np.eye(3)[a], (len(s), 1))  # noqa: E731
        assert value <= _risk(mdp, fixed, F, b) + 1e-12
    for _ in range(5):
        mixed = lambda t, s, c: rng.dirichlet(np.ones(3), size=len(s))  # noqa: E731
        assert value <= _risk(mdp, mixed, F, b) + 1e-12


def test_several_queries_at_once_agree_with_one_at_a_time():
    mdp = corr_mdp(0.5, 0.5, n_tasks=2).arrays()
    tables = np.stack([_table(And(Atom(0), Atom(1)), 2), _table(Or(Atom(0), Atom(1)), 2)])
    b = np.array([[0.5, 1.5], [2.5, 0.5]])
    together = min_failure_probability(mdp, tables, b)
    for k in range(2):
        assert together[k] == pytest.approx(
            min_failure_probability(mdp, tables[k : k + 1], b[k : k + 1])[0]
        )


@pytest.mark.parametrize("delta", [0.05, 0.2, 0.4, 0.99])
def test_best_return_within_a_limit_matches_brute_force(delta):
    mdp = corr_mdp(0.5, 0.5, horizon=2, n_tasks=1).arrays()
    F, b = Atom(0), (0.5, 99.0)
    risks, gains = [], []
    for first in itertools.product(range(3), repeat=2):
        for second in itertools.product(range(3), repeat=4):

            def policy(t, states, slack, first=first, second=second):
                done = np.round(b[0] - slack[:, 0]).astype(int)
                a = [
                    first[s] if t == 0 else second[2 * s + c]
                    for s, c in zip(states, done, strict=True)
                ]
                return np.eye(3)[a]

            Z, p = exact_return_law(mdp, policy, np.array(b))
            risks.append(float(p @ (Z[:, 0] <= b[0])))
            gains.append(float(p @ Z[:, 1]))
    mix = linprog(
        -np.array(gains),
        A_ub=[risks],
        b_ub=[delta],
        A_eq=[np.ones(len(gains))],
        b_eq=[1.0],
    )
    value = max_return_within(mdp, _table(F, 1)[None], np.array([b[:1]]), np.array([delta]))[0]
    if not mix.success:
        assert np.isnan(value)
    else:
        assert value == pytest.approx(-mix.fun)
