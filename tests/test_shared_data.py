"""M3 task B2: two critics, one fixed policy, one dataset."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import shared_data_critics as b2  # noqa: E402

from arbiter.eval import runs  # noqa: E402

SMALL = {
    "hidden": 16,
    "embed": 8,
    "batch_size": 32,
    "formulas_per_batch": 4,
    "replay_size": 4000,
}


@pytest.fixture(scope="module")
def setting():
    env = runs.load_config(ROOT / "configs", ["env=corr_mdp", "method=query_critic"])["env"]
    cfg = {
        "env": env,
        "kind": "arbiter_anchored",
        "order": 3,
        "seed": 0,
        "config": dict(SMALL),
    }
    policy = runs.build_model(cfg, ROOT / "splits")
    data = b2.collect(policy, 4000, seed=0)
    return env, policy, data


def critic(setting, kind, seed=0):
    env, policy, data = setting
    return b2.build_critic(kind, env, SMALL, policy, data, seed, ROOT / "splits")


def test_dataset_is_full_and_reproducible(setting):
    env, policy, data = setting
    assert data["done"].shape == (4000,)
    again = b2.collect(policy, 4000, seed=0)
    assert all(np.array_equal(data[k], again[k]) for k in data)


def test_both_critics_draw_the_same_minibatches(setting):
    models = [critic(setting, kind) for kind in b2.KINDS]
    for model in models:
        model.train(3)
    assert models[0].rng.bit_generator.state == models[1].rng.bit_generator.state


def test_policy_stays_fixed(setting):
    _, policy, _ = setting
    before = [p.clone() for p in policy.actor.parameters()]
    model = critic(setting, "query_critic")
    model.train(3)
    assert all(torch.equal(a, b) for a, b in zip(before, policy.actor.parameters(), strict=True))
    query = runs.training_queries(ROOT / "splits", setting[0])[0]
    states, slack = np.array([0, 1]), np.zeros((2, policy.d))
    np.testing.assert_array_equal(
        model.batch_policy(policy.gain, query)(0, states, slack),
        policy.batch_policy(policy.gain, query)(0, states, slack),
    )


def test_checkpoint_resumes_exactly(setting, tmp_path):
    whole = critic(setting, "arbiter_anchored")
    whole.train(6)
    first = critic(setting, "arbiter_anchored")
    b2.train_critic(first, 6, tmp_path, every=3, deadline=0.0)  # stops at the first save
    second = critic(setting, "arbiter_anchored")
    assert b2.train_critic(second, 6, tmp_path, every=3)
    pairs = zip(whole.moments.parameters(), second.moments.parameters(), strict=True)
    assert all(torch.equal(a, b) for a, b in pairs)


def test_evaluation_covers_every_critic(setting):
    env, policy, _ = setting
    critics = {(kind, 0): critic(setting, kind) for kind in b2.KINDS}
    queries = runs.training_queries(ROOT / "splits", env)[:2]
    tables, initial = b2.evaluate(policy, critics, queries, np.tile(policy.gain, (2, 1)))
    assert set(tables) == set(critics)
    for (kind, _), table in tables.items():
        rule = table[table.kind == "rule"]
        assert rule.weight.sum() == pytest.approx(2 * env["horizon"])
        assert (table.kind == "moment").any() == (kind == "arbiter_anchored")
    assert len(initial) == 2 * len(critics)
