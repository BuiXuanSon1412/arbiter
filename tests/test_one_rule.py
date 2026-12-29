"""Single-rule training must really be single-rule (scripts/one_rule.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from one_rule import METHODS, SHAPES, build, choose_rules, environment, shape  # noqa: E402


@pytest.fixture(scope="module")
def rules():
    return choose_rules(environment(METHODS[0])[1])


def test_one_rule_of_each_shape_that_needs_care(rules):
    assert [r for r, _, _ in rules] == list(SHAPES)
    for wanted, query, best in rules:
        assert shape(query.F, 5) == wanted
        assert 1.5 <= best < 4


@pytest.mark.parametrize("method", METHODS)
def test_every_training_specification_is_the_rule(rules, method):
    _, query, _ = rules[1]  # two tasks: the other three must not become gain
    model = build(method, query, 0, "cpu")
    omega, b, delta = model._draw_specs(7)
    assert np.array_equal(omega, np.tile([0, 0, 0, 0, 0, 1.0], (7, 1)))
    assert np.array_equal(model.gain, omega[0])
    assert np.array_equal(b, np.tile(np.array(query.b, dtype=float), (7, 1)))
    assert np.array_equal(delta, np.full(7, query.delta))
    assert model.formulas == [query.F]
