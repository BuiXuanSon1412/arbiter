"""The 8-goal test (docs/plan_8_goals.md): random rule splits and evaluation by simulation."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from arbiter.eval.rollout import exact_return_law, stream_rng
from arbiter.eval.runs import build_model, load_config, split_queries, train, true_risk
from arbiter.eval.simulate import clopper_pearson, simulate_return_law, simulate_settings
from arbiter.eval.tradeoff import TaskTree, evaluate_settings
from arbiter.logic.canonical import canonical_key
from arbiter.logic.formula import formula_from_dict
from arbiter.logic.random_splits import build_random_splits, random_structure
from arbiter.logic.splits import load_split

ROOT = Path(__file__).parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/experiment/eight.yaml").read_text())["splits"]


def test_random_rules_depend_on_exactly_the_stated_number_of_goals():
    rng = np.random.default_rng(0)
    for k in (4, 5, 6):
        keys = {canonical_key(random_structure(k, rng)) for _ in range(30)}
        assert all(key.startswith(f"{k}:") for key in keys)
        assert len(keys) > 10


def test_random_splits_have_the_planned_orders_and_are_reproducible(tmp_path):
    first = build_random_splits(tmp_path / "a", CONFIG)
    assert first == build_random_splits(tmp_path / "b", CONFIG)
    assert set(first) == {"train", "val", "probe"}  # no test split
    orders, keys = {}, {}
    for name in first:
        entries = load_split(tmp_path / "a", name, phase="train" if name == "train" else "val")
        assert all(e["n_tasks"] == 8 and len(e["queries"]) == 1 for e in entries)
        rules = [formula_from_dict(e["queries"][0]["formula"]) for e in entries]
        orders[name] = {len(F.variables()) for F in rules}
        keys[name] = {canonical_key(F) for F in rules}
        assert all(len(e["queries"][0]["b"]) == 9 for e in entries)
    assert orders == {"train": {1, 2, 3}, "val": {3}, "probe": {4, 5, 6}}
    assert not keys["train"] & (keys["val"] | keys["probe"])
    train_b = load_split(tmp_path / "a", "train", phase="train")
    assert {x for e in train_b for x in e["queries"][0]["b"][:8]} == {0.5, 2.5}


def small_model(n_tasks):
    cfg = load_config(
        ROOT / "configs", ["env=corr_mdp", "method=arbiter_anchored", "config.hidden=16"]
    )
    model = build_model(cfg, ROOT / "splits")
    model.train(3)
    entries = split_queries(ROOT / "splits", "val", "val", cfg["env"])
    return model, entries[0][0]


def test_simulation_matches_the_exact_law_within_sampling_error():
    model, query = small_model(5)
    policy = model.batch_policy(model.gain, query)
    exact = exact_return_law(model.mdp, policy, np.array(query.b))
    rng = stream_rng("val", 0)
    sampled = simulate_return_law(model.mdp, policy, np.array(query.b), 40_000, rng)
    p = true_risk(exact, query)
    assert true_risk(sampled, query) == pytest.approx(p, abs=4 * np.sqrt(p * (1 - p) / 40_000))
    assert sampled[1] @ (sampled[0] @ model.gain) == pytest.approx(
        exact[1] @ (exact[0] @ model.gain), abs=0.05
    )


def test_simulated_settings_match_the_exact_ones():
    model, query = small_model(5)
    tree = TaskTree(model.mdp, n_tasks=5, gain=model.gain)
    deltas = (0.0, 1.0)
    for greedy in (False, True):
        risk, reward = evaluate_settings(model, tree, query, deltas, greedy=greedy)
        estimate, gain = simulate_settings(
            model, query, deltas, greedy=greedy, episodes=40_000, rng=stream_rng("val", 1)
        )
        np.testing.assert_allclose(estimate, risk, atol=0.012)
        np.testing.assert_allclose(gain, reward, atol=0.05)


def test_clopper_pearson_contains_the_frequency_and_narrows():
    low, high = clopper_pearson(np.array([0, 50, 1000]), 1000)
    assert low[0] == 0 and high[2] == 1
    assert low[1] < 0.05 < high[1] < 0.07
    narrow = clopper_pearson(np.array([500]), 10_000)
    assert narrow[1][0] - narrow[0][0] < high[1] - low[1]


def test_training_with_simulation_records_the_same_columns(tmp_path):
    cfg = load_config(
        ROOT / "configs",
        [
            "env=corr_mdp",
            "method=arbiter_anchored",
            "config.hidden=16",
            "iterations=4",
            "checkpoint_every=2",
            "gate_specs=3",
        ],
    )
    cfg["env"] = cfg["env"] | {"simulate": 500}
    run = train(cfg, ROOT / "splits", tmp_path)
    import pandas as pd

    metrics = pd.read_parquet(run / "metrics.parquet")
    assert len(metrics) == 3 and metrics.risk_error.between(0, 1).all()


def test_blocks_are_ahead_only_if_the_paired_interval_is_above_zero():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from m3_eight import ahead

    five = np.arange(5.0)
    assert ahead(five + 1.0, five)
    assert not ahead(five + np.array([1, -1, 1, -1, 0]), five)
    assert not ahead(np.array([9, 9, 9, 9, np.nan]), five)  # a missed rate counts against
    assert ahead(five, np.full(5, np.nan))
