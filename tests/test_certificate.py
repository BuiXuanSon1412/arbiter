"""README section 8.4, radius; plus the refusal and rounding rules of section 5.3."""

import numpy as np
import pytest

from arbiter.logic.formula import And, Atom, Or
from arbiter.risk.certificate import BankMoments, certify, hoeffding_radius


@pytest.mark.parametrize(("N", "expected"), [(10_000, 0.0269), (100_000, 0.0085)])
def test_radius(N, expected):
    eta = hoeffding_radius(d=5, order=3, grid_size=5, n_policies=32, zeta=0.05, n_episodes=N)
    assert eta == pytest.approx(expected, abs=5e-5)


def bank_of(*samples, grid=((0.0, 1.0), (0.0, 1.0)), order=2):
    return BankMoments.from_returns([np.array(s, dtype=float) for s in samples], grid, order)


def test_threshold_is_rounded_up_and_ties_fail():
    bank = bank_of([[0.0, 5.0], [1.0, 5.0]])
    F, u = Atom(0), np.array([1.0])
    assert certify(bank, 0.0, F, [-3.0, 0.0], 1.0, u).risk_bounds[0] == pytest.approx(0.5)
    assert certify(bank, 0.0, F, [0.2, 0.0], 1.0, u).risk_bounds[0] == pytest.approx(1.0)


def test_above_grid_means_certain_failure():
    bank = bank_of([[5.0, 5.0], [5.0, 0.0]])
    u = np.array([1.0])
    both = certify(bank, 0.1, And(Atom(0), Atom(1)), [2.0, 0.0], 1.0, u)
    assert both.risk_bounds[0] == pytest.approx(0.6)  # P(e_1) = 0.5, plus eta
    either = certify(bank, 0.1, Or(Atom(0), Atom(1)), [2.0, 0.0], 0.99, u)
    assert either.refused
    assert either.risk_bounds[0] == pytest.approx(1.0)


def test_refuses_when_no_mixture_is_feasible():
    dep = certify(bank_of([[0.0, 0.0]]), 0.0, Atom(0), [0.0, 0.0], 0.5, np.array([1.0]))
    assert dep.refused
    assert dep.weights is None and dep.value is None


def test_inconsistent_moments_refuse():
    bank = bank_of([[0.0, 0.0]], [[5.0, 5.0]])
    bank.moments[frozenset({0, 1})][0] = 1.0
    bank.moments[frozenset({0})][0] = 0.0
    dep = certify(bank, 0.0, Atom(0), [0.0, 0.0], 0.5, np.array([1.0, 0.0]))
    assert dep.refused
