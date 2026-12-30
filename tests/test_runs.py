"""Run records and the train, build_library and evaluate steps (README sections 3 and 10)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from arbiter.baselines.return_bank import monotone_query_count
from arbiter.eval import runs
from arbiter.logic.splits import LeakageError

ROOT = Path(__file__).parents[1]


def test_query_count_covers_every_monotone_rule_at_every_grid_threshold():
    assert monotone_query_count(2, grid_size=1) == 4  # x0, x1, AND, OR
    assert monotone_query_count(3, grid_size=2) == 18 * 8
    assert monotone_query_count(5, grid_size=3) == 7579 * 243


def test_config_merges_env_and_method_and_applies_overrides():
    cfg = runs.load_config(
        ROOT / "configs",
        ["env=corr_mdp", "method=arbiter_anchored", "seed=3", "iterations=7", "config.hidden=16"],
    )
    assert cfg["env"]["name"] == "corr_mdp" and cfg["env"]["n_tasks"] == 5
    assert cfg["seed"] == 3 and cfg["iterations"] == 7 and cfg["config"]["hidden"] == 16
    with pytest.raises(ValueError):
        runs.load_config(ROOT / "configs", ["env=parity", "method=query_critic", "typo=1"])


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    cfg = runs.load_config(
        ROOT / "configs",
        [
            "env=parity",
            "method=arbiter_anchored",
            "seed=0",
            "iterations=5",
            "gate_specs=3",
            "library_size=4",
            "config.hidden=16",
            "config.batch_size=32",
        ],
    )
    run = runs.train(cfg, ROOT / "splits", tmp_path_factory.mktemp("results"))
    runs.build_library(run, ROOT / "splits", episodes=500, order=3, zeta=0.05)
    return run


def test_training_leaves_a_complete_run_folder(run_dir):
    for name in ("config.yaml", "metrics.parquet", "git_sha.txt", "env.txt", "model.pt"):
        assert (run_dir / name).exists(), name
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["seed"] == 0
    metrics = pd.read_parquet(run_dir / "metrics.parquet")
    assert len(metrics) == 3
    assert np.all((metrics.risk_error >= 0) & (metrics.risk_error <= 1))


def test_evaluation_reports_both_certificates_on_the_same_episodes(run_dir):
    table = runs.evaluate(run_dir, ROOT / "splits", phase="val")
    assert (run_dir / "eval_val.parquet").exists()
    assert set(table["mode"]) == {"certified", "direct"}
    certified = table[table["mode"] == "certified"]
    assert set(certified.method) == {"arbiter_anchored", "return_bank"}
    assert certified.groupby("method").size().nunique() == 1
    refused = certified[certified.refused]
    assert not refused.violated.any()


def test_evaluation_cannot_run_in_the_training_phase(run_dir):
    with pytest.raises((LeakageError, ValueError)):
        runs.evaluate(run_dir, ROOT / "splits", phase="train")


def test_thresholds_round_up_to_the_grid():
    grid = [0.5, 1.5]
    assert runs.round_up((0.0, 1.5, 2.0, 9.0), grid, 3) == (0.5, 1.5, float("inf"), 9.0)


@pytest.mark.parametrize("method", ["fixed_b1", "random_basis"])
def test_baseline_bases_run_through_certification_and_evaluation(method, tmp_path):
    settings = ["iterations=3", "gate_specs=2", "library_size=3", "config.hidden=16"]
    cfg = runs.load_config(ROOT / "configs", ["env=parity", f"method={method}", *settings])
    run = runs.train(cfg, ROOT / "splits", tmp_path)
    runs.build_library(run, ROOT / "splits", episodes=200, order=None, zeta=0.05)
    table = runs.evaluate(run, ROOT / "splits", phase="val")
    assert set(table[table["mode"] == "certified"].method) == {method, "return_bank"}


def test_training_records_its_progress_and_keeps_snapshots(tmp_path):
    settings = ["iterations=5", "checkpoint_every=1", "gate_specs=2", "config.hidden=16"]
    cfg = runs.load_config(ROOT / "configs", ["env=parity", "method=query_critic", *settings])
    run = runs.train(cfg, ROOT / "splits", tmp_path)

    history = pd.read_parquet(run / "history.parquet")
    assert list(history.iteration) == [1, 2, 3, 4, 5]
    columns = ["critic_loss", "entropy", "multiplier", "risk_error", "excess", "return_gain"]
    assert np.isfinite(history[columns].to_numpy()).all()
    # A snapshot every second checkpoint, and always the final policy.
    assert sorted(p.name for p in (run / "snapshots").iterdir()) == [
        "000002.pt",
        "000004.pt",
        "000005.pt",
    ]


def test_snapshot_library_spreads_policies_over_the_saved_weights(tmp_path):
    settings = ["iterations=6", "checkpoint_every=1", "gate_specs=2", "config.hidden=16"]
    cfg = runs.load_config(
        ROOT / "configs",
        ["env=parity", "method=query_critic", "library_size=4", *settings],
    )
    run = runs.train(cfg, ROOT / "splits", tmp_path)
    runs.build_library(run, ROOT / "splits", episodes=200, order=None, zeta=0.05)
    final = np.load(run / "library.npz")
    runs.build_library(run, ROOT / "splits", episodes=200, order=None, zeta=0.05, snapshots=True)
    spread = np.load(run / "library_snapshots.npz")

    # Same specifications; only the weights differ.
    assert np.array_equal(spread["index"], final["index"])
    assert np.array_equal(spread["omegas"], final["omegas"])
    assert list(spread["snapshot"]) == [2, 2, 4, 6]  # evenly over 2, 4, 6
    assert "snapshot" not in final.files

    table = runs.evaluate(run, ROOT / "splits", phase="val", snapshots=True)
    assert (run / "eval_val_snapshots.parquet").exists()
    assert not (run / "eval_val.parquet").exists()
    assert set(table["mode"]) == {"certified"}
    with pytest.raises(ValueError):
        runs.evaluate(run, ROOT / "splits", phase="test", snapshots=True)
