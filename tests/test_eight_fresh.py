"""The repeat of the 8-goal test on fresh rules (docs/plan_8_goals_repeat.md)."""

import sys
from pathlib import Path

import pytest
import yaml

from arbiter.eval.runs import build_model, load_config
from arbiter.logic.canonical import canonical_key
from arbiter.logic.formula import formula_from_dict
from arbiter.logic.random_splits import build_fresh_probe
from arbiter.logic.splits import load_split

ROOT = Path(__file__).parents[1]
OLD = ROOT / "splits8"
CONFIG = yaml.safe_load((ROOT / "configs/experiment/eight_fresh.yaml").read_text())["splits"]
sys.path.insert(0, str(ROOT / "scripts"))


def keys(directory, name):
    entries = load_split(directory, name, phase="train" if name == "train" else "val")
    return [canonical_key(formula_from_dict(e["queries"][0]["formula"])) for e in entries]


def test_fresh_probe_shares_no_rule_with_the_old_splits_and_keeps_training(tmp_path):
    first = build_fresh_probe(tmp_path / "a", CONFIG, OLD)
    assert first == build_fresh_probe(tmp_path / "b", CONFIG, OLD)
    for name in ("train", "val"):
        assert (tmp_path / "a" / f"{name}.json").read_bytes() == (OLD / f"{name}.json").read_bytes()
    fresh = set(keys(tmp_path / "a", "probe"))
    assert not fresh & {k for name in ("train", "val", "probe") for k in keys(OLD, name)}
    counts = {n: sum(k.startswith(f"{n}:") for k in fresh) for n in (4, 5, 6)}
    assert counts == CONFIG["probe_rules"] and sum(counts.values()) == 36
    assert len(load_split(tmp_path / "a", "probe", phase="val")) == 36 * 2 * 3


def test_impossible_number_of_fresh_rules_is_refused(tmp_path):
    with pytest.raises(ValueError, match="fresh"):
        build_fresh_probe(tmp_path, CONFIG | {"probe_rules": {4: 9}}, OLD)


def test_committed_fresh_splits_match_their_recipe(tmp_path):
    digest = build_fresh_probe(tmp_path, CONFIG, OLD)
    for name, value in digest.items():
        assert (ROOT / CONFIG["directory"] / f"{name}.json.sha256").read_text().strip() == value


@pytest.mark.parametrize("method", ["arbiter_anchored", "joint_mmd"])
def test_both_methods_train_with_the_fixed_rule_reader(method):
    import m3_eight

    settings = [f"config.{k}={v}" for k, v in m3_eight.FIX.items()]
    cfg = load_config(
        ROOT / "configs",
        ["env=corr_mdp8", f"method={method}", "config.hidden=16", "config.batch_size=32"]
        + settings,
    )
    model = build_model(cfg, OLD)
    assert model.encoder.pool == "mean"
    before = [p.detach().clone() for p in model.encoder.parameters()]
    model.train(3)
    after = list(model.encoder.parameters())
    assert any(not a.equal(b) for a, b in zip(after, before, strict=True))


def test_runs_without_the_fix_are_refused():
    import m3_eight

    good = {"iterations": 20000, "config": {"batch_size": 1024} | m3_eight.FIX}
    m3_eight.check_settings(good)
    for bad in (
        good | {"iterations": 10000},
        good | {"config": {"batch_size": 1024}},
        good | {"config": good["config"] | {"batch_size": 256}},
    ):
        with pytest.raises(SystemExit):
            m3_eight.check_settings(bad)
