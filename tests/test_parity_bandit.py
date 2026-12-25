"""README section 8.3. Laws are written out here; the environment itself is M2."""

import numpy as np
import pytest

from arbiter.logic.formula import And, Atom
from arbiter.risk.certificate import BankMoments, certify
from arbiter.risk.interval_lp import interval
from conftest import moments, subsets

BITS = {"even": ["000", "011", "101", "110"], "odd": ["111", "100", "010", "001"], "safe": ["000"]}
GAIN = {"even": 0.5, "odd": 1.0, "safe": 0.0}
ACTIONS = ["even", "odd", "safe"]
QUERY = And(Atom(0), Atom(1), Atom(2))


def law(action):
    """Law of the three failure bits; bit i of the index is e_i."""
    p = np.zeros(8)
    for s in BITS[action]:
        p[sum(int(c) << i for i, c in enumerate(s))] += 1 / len(BITS[action])
    return p


def returns(action):
    Z = np.array([[1 - int(c) for c in s] + [GAIN[action]] for s in BITS[action]], dtype=float)
    return Z, np.full(len(Z), 1 / len(Z))


@pytest.mark.parametrize(("action", "triple"), [("even", 0.0), ("odd", 0.25)])
def test_true_moments(action, triple):
    m = moments(law(action), subsets(3, 3), 3)
    for S, value in m.items():
        assert value == {0: 1, 1: 0.5, 2: 0.25, 3: triple}[len(S)]


@pytest.mark.parametrize("action", ["even", "odd"])
@pytest.mark.parametrize(("order", "upper"), [(1, 0.5), (2, 0.25)])
def test_intervals(action, order, upper):
    basis = subsets(3, order)
    res = interval(QUERY, basis, moments(law(action), basis, 3), 0.0, 3)
    assert res.status == "ok"
    assert res.L == pytest.approx(0, abs=1e-9)
    assert res.U == pytest.approx(upper, abs=1e-9)


@pytest.mark.parametrize(
    ("order", "delta", "mixture", "single"),
    [
        (2, 0.05, 0.2, 0.0),
        (2, 0.10, 0.4, 0.0),
        (2, 0.25, 1.0, 1.0),
        (3, 0.05, 0.6, 0.5),
        (3, 0.10, 0.7, 0.5),
        (3, 0.25, 1.0, 1.0),
    ],
)
def test_best_certified_value(order, delta, mixture, single):
    bank = BankMoments.from_laws([returns(a) for a in ACTIONS], grid=[[0.5]] * 4, order=order)
    utilities = np.array([GAIN[a] for a in ACTIONS])
    dep = certify(bank, 0.0, QUERY, [0.5] * 4, delta, utilities)
    assert not dep.refused
    assert dep.value == pytest.approx(mixture, abs=1e-8)
    assert dep.weights.sum() == pytest.approx(1)
    assert dep.weights @ dep.risk_bounds <= delta + 1e-9
    assert utilities[dep.risk_bounds <= delta + 1e-9].max() == pytest.approx(single)
