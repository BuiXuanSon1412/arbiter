"""Equivalent, wider ways of writing a training rule."""

import numpy as np
import pytest

from arbiter.algo.neural import NeuralArbiter, NeuralConfig
from arbiter.envs.corr_mdp import corr_mdp
from arbiter.logic.formula import And, Atom, KofN, Or, Query, cube_points
from arbiter.logic.rewrite import widen

A, B, C = Atom(0), Atom(1), Atom(2)
RULES = [A, And(A, B), Or(A, B), And(A, Or(B, C)), Or(A, And(B, C)), KofN(2, A, B, C)]


def width(F):
    return 0 if isinstance(F, Atom) else max([len(F.args), *(width(a) for a in F.args)])


@pytest.mark.parametrize("F", RULES)
def test_rewriting_never_changes_the_rule(F):
    rng, points = np.random.default_rng(0), cube_points(3)
    for _ in range(200):
        G = widen(F, rng, 10)
        np.testing.assert_array_equal(G.evaluate(points), F.evaluate(points))
        assert set(G.leaves()) == set(F.leaves())


def test_rewriting_reaches_wide_rules_and_keeps_the_original_too():
    rng = np.random.default_rng(0)
    widths = [width(widen(Or(A, B), rng, 10)) for _ in range(300)]
    assert min(widths) == 2 and max(widths) == 12


def small(**kwargs):
    config = NeuralConfig(hidden=16, embed=8, batch_size=16, formulas_per_batch=2, **kwargs)
    b = (0.5, 0.5, 0.5, 0.0)
    queries = [Query(F, b, 0.1) for F in RULES[:4]]
    mdp = corr_mdp(0.5, 0.5, 4, 3).arrays()
    return NeuralArbiter(mdp, queries, thresholds=(0.5, 2.5), order=3, seed=0, config=config)


def test_training_runs_with_rewriting_and_decodes_the_original_rule():
    model = small(rule_rewrites=6, rule_pool="mean", rule_norm=True, rule_loss=1.0)
    model.train(5)
    assert set(model._alpha) <= set(model.formulas)


def test_rewriting_is_off_by_default():
    model = small()
    F = model.formulas[0]
    before = model.rng.bit_generator.state
    assert model._written(F) is F
    assert model.rng.bit_generator.state == before
