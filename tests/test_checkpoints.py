"""An interrupted run resumes to the same result as an uninterrupted one."""

from pathlib import Path

import pandas as pd
import pytest
import torch

from arbiter.eval import runs

ROOT = Path(__file__).parents[1]
SETTINGS = [
    "env=parity",
    "seed=0",
    "iterations=6",
    "checkpoint_every=2",
    "gate_specs=2",
    "config.hidden=16",
    "config.batch_size=32",
]


class Interrupted(Exception):
    pass


def _config(method):
    return runs.load_config(ROOT / "configs", [f"method={method}", *SETTINGS])


def _weights(run):
    return torch.load(run / "model.pt", weights_only=True)


@pytest.mark.parametrize("method", ["arbiter_anchored", "query_critic"])
def test_resumed_training_matches_uninterrupted_training(method, tmp_path, monkeypatch):
    whole = runs.train(_config(method), ROOT / "splits", tmp_path / "whole")

    save = runs.save_checkpoint

    def save_then_stop(path, model, done, seconds):
        save(path, model, done, seconds)
        if done == 4:
            raise Interrupted

    monkeypatch.setattr(runs, "save_checkpoint", save_then_stop)
    with pytest.raises(Interrupted):
        runs.train(_config(method), ROOT / "splits", tmp_path / "parts")
    monkeypatch.undo()
    (part,) = (tmp_path / "parts").iterdir()
    assert (part / "checkpoint.pt").exists() and not (part / "model.pt").exists()

    resumed = runs.train(_config(method), ROOT / "splits", tmp_path / "parts", resume=part)

    assert resumed == part and not (part / "checkpoint.pt").exists()
    a, b = _weights(whole), _weights(part)
    for module in a:
        for key in a[module]:
            assert torch.equal(a[module][key], b[module][key]), f"{module}.{key}"
    columns = ["spec", "risk_estimate", "risk_exact"]
    pd.testing.assert_frame_equal(
        pd.read_parquet(whole / "metrics.parquet")[columns],
        pd.read_parquet(part / "metrics.parquet")[columns],
    )


def test_resuming_refuses_a_different_configuration(tmp_path):
    cfg = _config("arbiter_anchored")
    run = runs.train(cfg, ROOT / "splits", tmp_path)
    with pytest.raises(ValueError):
        runs.train(cfg | {"seed": 1}, ROOT / "splits", tmp_path, resume=run)


def test_find_run_matches_environment_method_and_seed(tmp_path):
    cfg = _config("arbiter_anchored")
    assert runs.find_run(cfg, tmp_path) is None
    run = runs.train(cfg, ROOT / "splits", tmp_path)
    assert runs.find_run(cfg, tmp_path) == run
    assert runs.find_run(cfg | {"seed": 1}, tmp_path) is None
    with pytest.raises(ValueError):  # same name, other settings: never mix them silently
        runs.find_run(cfg | {"iterations": 7}, tmp_path)


def test_run_folder_keeps_the_source_it_ran(tmp_path):
    run = runs.train(_config("arbiter_anchored"), ROOT / "splits", tmp_path)
    clean = not (run / "git_sha.txt").read_text().strip().endswith("-dirty")
    assert clean or (run / "source.tar.gz").exists()
