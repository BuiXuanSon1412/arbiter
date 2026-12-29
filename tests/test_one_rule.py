"""Single-rule training must really be single-rule (scripts/one_rule.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from one_rule import (  # noqa: E402
    METHODS,
    SHAPES,
    VARIANTS,
    best_mixture,
    build,
    choose_rules,
    environment,
    shape,
)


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


@pytest.mark.parametrize("method", METHODS)
def test_as_trained_keeps_the_settings_of_the_first_run(rules, method):
    config = build(method, rules[0][1], 0, "cpu").config
    assert (config.logit_penalty, config.temperature, config.final_temperature) == (
        1e-2,
        0.02,
        None,
    )


@pytest.mark.parametrize("method", METHODS)
def test_less_random_drops_the_penalty_and_fades_the_entropy(rules, method):
    model = build(method, rules[0][1], 0, "cpu", "less-random")
    assert model.config.logit_penalty == 0.0
    used = []
    model._collect = lambda: None
    model._update = lambda: used.append(model._temperature)
    model.train(4)
    assert used == pytest.approx([0.02, 0.015, 0.01, 0.005])
    # A resumed run continues the same schedule.
    used.clear()
    model.train(4, start=2)
    assert used == pytest.approx([0.01, 0.005])


def test_variants_write_to_different_folders():
    folders = [folder for _, folder in VARIANTS.values()]
    assert len(set(folders)) == len(folders)
    assert VARIANTS["as-trained"] == ({}, "one_rule")


def test_best_mixture_blends_a_cautious_and_a_bold_policy():
    risk, reward = np.array([0.1, 0.3, 0.4]), np.array([1.0, 3.0, 3.1])
    assert best_mixture(risk, reward, 0.2) == pytest.approx((0.2, 2.0))
    assert best_mixture(risk, reward, 0.05) is None
