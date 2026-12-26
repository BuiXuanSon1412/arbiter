"""README section 7.1: what the generated query splits contain."""

from pathlib import Path

import pytest
import yaml

from arbiter.logic.canonical import canonical_key, truth_table
from arbiter.logic.formula import And, Atom, KofN, Or, formula_from_dict, formula_to_dict
from arbiter.logic.splits import (
    LeakageError,
    build_probe,
    build_splits,
    load_split,
    monotone_structures,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/experiment/main.yaml").read_text())["splits"]
A, B, C = Atom(0), Atom(1), Atom(2)


def keys(formulas):
    return {canonical_key(F) for F in formulas}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    directory = tmp_path_factory.mktemp("splits")
    digests = build_splits(directory, CONFIG)
    # Generation is checked here; nothing is trained or selected on these queries.
    data = {name: load_split(directory, name, phase="test") for name in ("train", "val", "test")}
    return digests, data


def structures(entries):
    return {canonical_key(formula_from_dict(q["formula"])) for e in entries for q in e["queries"]}


def test_structure_counts():
    assert [len(monotone_structures(n)) for n in range(1, 6)] == [1, 2, 5, 20, 180]


def test_formula_round_trip():
    F = Or(And(A, B), KofN(2, A, B, C))
    assert formula_from_dict(formula_to_dict(F)) == KofN(1, KofN(2, A, B), KofN(2, A, B, C))


def test_allocation_of_structures(built):
    _, data = built
    assert structures(data["train"]) == keys([A, And(A, B), Or(A, B), And(A, Or(B, C))])
    assert structures(data["val"]) == keys([Or(A, And(B, C)), Or(A, B, C)])
    test = structures(data["test"])
    assert keys([And(A, B, C), KofN(2, A, B, C)]) <= test
    orders = [int(k.split(":")[0]) for k in test]
    assert (orders.count(3), orders.count(4), orders.count(5)) == (2, 20, 20)


def test_no_structure_is_shared_between_splits(built):
    _, data = built
    found = [structures(data[name]) for name in ("train", "val", "test")]
    assert not (found[0] & found[1] or found[0] & found[2] or found[1] & found[2])


def test_thresholds_and_limits(built):
    _, data = built
    for name, entries in data.items():
        held_out = []
        for entry in entries:
            for q in entry["queries"]:
                F = formula_from_dict(q["formula"])
                used = [q["b"][i] for i in F.variables()]
                assert len(q["b"]) == entry["n_tasks"] + 1
                assert max(F.variables()) < entry["n_tasks"]
                assert q["delta"] in CONFIG["deltas"]
                if entry["env"] == "parity":
                    assert set(q["b"][:3]) == {0.5}
                else:
                    held_out.append(1.5 in used)
        # Training never sees 1.5; validation and test have queries with and without it.
        assert set(held_out) == ({False} if name == "train" else {False, True})


def test_simultaneous_queries_only_at_test(built):
    _, data = built
    for name in ("train", "val"):
        assert all(len(e["queries"]) == 1 for e in data[name])
    sizes = [len(e["queries"]) for e in data["test"]]
    assert sizes.count(2) + sizes.count(3) == CONFIG["test_query_sets"]


def test_generation_matches_the_committed_hashes(built):
    """Only the hash sidecars are read, never the committed test queries."""
    digests, _ = built
    for name, digest in digests.items():
        assert (ROOT / "splits" / f"{name}.json.sha256").read_text().strip() == digest


def test_training_covers_every_placement(built):
    """An unseen formula must not also involve a task never seen in that role."""
    _, data = built
    for env, n_tasks, atoms, pairs, mixed in [("parity", 3, 3, 3, 3), ("corr_mdp", 5, 5, 10, 30)]:
        seen = {
            truth_table(formula_from_dict(q["formula"]), n_tasks).tobytes()
            for e in data["train"]
            if (e["env"], e["n_tasks"]) == (env, n_tasks)
            for q in e["queries"]
        }
        assert len(seen) == atoms + 2 * pairs + mixed


def test_probe_is_order_five_and_disjoint_from_every_split(built, tmp_path):
    _, data = built
    digest = build_probe(tmp_path, CONFIG)
    probe = load_split(tmp_path, "probe", phase="val")
    found = structures(probe)
    assert len(found) == CONFIG["probe_structures"]
    assert {k.split(":")[0] for k in found} == {"5"}
    for name in ("train", "val", "test"):
        assert not found & structures(data[name])
    assert {(e["env"], e["n_tasks"]) for e in probe} == {("corr_mdp", 5)}
    assert (ROOT / "splits/probe.json.sha256").read_text().strip() == digest


def test_probe_is_closed_to_training(tmp_path):
    build_probe(tmp_path, CONFIG)
    with pytest.raises(LeakageError):
        load_split(tmp_path, "probe", phase="train")
