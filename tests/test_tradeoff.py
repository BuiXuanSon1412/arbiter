"""Fast exact evaluation of one policy at several settings, and the reward frontier."""

from pathlib import Path

import numpy as np
import pytest

from arbiter.eval.rollout import exact_return_law
from arbiter.eval.runs import build_model, load_config, split_queries, true_risk
from arbiter.eval.tradeoff import TaskTree, actor_probs, best_reward, evaluate_settings
from arbiter.logic.formula import Query

ROOT = Path(__file__).parents[1]


def test_task_tree_gives_the_same_risk_and_reward_as_the_full_return_law():
    cfg = load_config(
        ROOT / "configs", ["env=corr_mdp", "method=arbiter_anchored", "config.hidden=16"]
    )
    model = build_model(cfg, ROOT / "splits")
    model.train(3)
    entries = split_queries(ROOT / "splits", "val", "val", cfg["env"])
    queries = [e[0] for e in entries if len(e) == 1][:2]
    tree = TaskTree(model.mdp, n_tasks=cfg["env"]["n_tasks"], gain=model.gain)
    deltas = (0.0, 0.1, 1.0)
    for query in queries:
        for greedy in (False, True):
            risk, reward = evaluate_settings(model, tree, query, deltas, greedy=greedy)
            for k, delta in enumerate(deltas):
                told = Query(query.F, query.b, delta)
                policy = model.batch_policy(model.gain, told, greedy=greedy)
                Z, p = exact_return_law(model.mdp, policy, np.array(query.b))
                assert risk[k] == pytest.approx(true_risk((Z, p), query), abs=1e-6)
                assert reward[k] == pytest.approx(p @ (Z @ model.gain), abs=1e-6)
    assert actor_probs  # part of the public interface


def test_best_reward_mixes_the_two_settings_around_the_target():
    share = np.array([0.0, 0.4, 0.2, 0.6])
    reward = np.array([1.0, 5.0, 1.5, 5.5])
    assert best_reward(share, reward, 0.2) == pytest.approx(3.0)  # halfway from 0 to 0.4
    assert best_reward(share, reward, 0.6) == pytest.approx(5.5)
    assert best_reward(share, reward, 1.0) == pytest.approx(5.5)
    assert np.isnan(best_reward(share[1:], reward[1:], 0.1))  # nothing is that strict
