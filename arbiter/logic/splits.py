"""Hashed query split files, with the test split locked outside the test phase."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from arbiter.logic.canonical import canonical_key, truth_table
from arbiter.logic.formula import And, Atom, Formula, KofN, Or, formula_to_dict

SPLITS = ("train", "val", "test", "probe")
PHASES = ("train", "val", "test")


class LeakageError(RuntimeError):
    """Test queries were requested outside the test phase."""


def write_split(directory: Path, name: str, queries: list[Any]) -> str:
    """Write `<name>.json` and its SHA-256 sidecar; returns the digest."""
    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}")
    data = json.dumps(queries, indent=2, sort_keys=True).encode()
    digest = hashlib.sha256(data).hexdigest()
    (Path(directory) / f"{name}.json").write_bytes(data)
    (Path(directory) / f"{name}.json.sha256").write_text(digest + "\n")
    return digest


def load_split(directory: Path, name: str, *, phase: str) -> list[Any]:
    """Load a split after checking the phase and the file hash."""
    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}")
    if phase not in PHASES:
        raise ValueError(f"unknown phase {phase!r}")
    if name == "test" and phase != "test":
        raise LeakageError("test queries can only be loaded with --phase test")
    if name == "probe" and phase == "train":
        raise LeakageError("probe queries are for reporting, never for training")
    data = (Path(directory) / f"{name}.json").read_bytes()
    expected = (Path(directory) / f"{name}.json.sha256").read_text().strip()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for split {name!r}")
    return json.loads(data)


PARITY_THRESHOLD = 0.5  # binary rewards, so there is only one useful threshold
ENV_TASKS = (("parity", 3), ("corr_mdp", 3), ("corr_mdp", 5))
_A, _B, _C = Atom(0), Atom(1), Atom(2)
TRAIN_STRUCTURES = (_A, And(_A, _B), Or(_A, _B), And(_A, Or(_B, _C)))
VAL_STRUCTURES = (Or(_A, And(_B, _C)), Or(_A, _B, _C))
TEST_ORDER_3 = (And(_A, _B, _C), KofN(2, _A, _B, _C))


def _monotone_tables(n: int) -> list[np.ndarray]:
    """All monotone truth tables on n variables, bit i of the index for variable i."""
    if n == 0:
        return [np.array([0]), np.array([1])]
    lower = _monotone_tables(n - 1)
    return [np.r_[lo, hi] for lo in lower for hi in lower if np.all(lo <= hi)]


def monotone_formula_count(n: int) -> int:
    """Number of non-constant monotone formulas over n given variables."""
    return len(_monotone_tables(n)) - 2


def _formula_from_table(table: np.ndarray, n: int) -> Formula:
    """k-of-n for symmetric functions, otherwise the minimal disjunctive normal form."""
    weight = np.array([bin(x).count("1") for x in range(2**n)])
    for k in range(1, n + 1):
        if np.array_equal(table, weight >= k):
            return KofN(k, *[Atom(i) for i in range(n)])
    true = [int(x) for x in np.flatnonzero(table)]
    minimal = [x for x in true if not any(y != x and x & y == y for y in true)]
    terms = [[Atom(i) for i in range(n) if x >> i & 1] for x in minimal]
    clauses = [t[0] if len(t) == 1 else And(*t) for t in terms]
    return clauses[0] if len(clauses) == 1 else Or(*clauses)


def monotone_structures(n: int) -> list[Formula]:
    """One formula per monotone function of exactly n variables, up to relabeling."""
    found: dict[str, Formula] = {}
    for table in _monotone_tables(n):
        if table[0] or not table[-1]:
            continue
        F = _formula_from_table(table, n)
        if len(F.variables()) == n:
            found.setdefault(canonical_key(F), F)
    return [found[key] for key in sorted(found)]


def _relabel(F: Formula, tasks: tuple[int, ...]) -> Formula:
    if isinstance(F, Atom):
        return Atom(tasks[F.index])
    return KofN(F.k, *[_relabel(a, tasks) for a in F.args])


def _placements(
    F: Formula, n_tasks: int, count: int | None, rng: np.random.Generator
) -> list[Formula]:
    """Up to `count` (None: all) logically different ways to put F on the tasks."""
    n = len(F.variables())
    distinct: dict[bytes, Formula] = {}
    for tasks in itertools.permutations(range(n_tasks), n):
        G = _relabel(F, tasks)
        distinct.setdefault(truth_table(G, n_tasks).tobytes(), G)
    options = list(distinct.values())
    if count is None:
        return options
    chosen = rng.choice(len(options), size=min(count, len(options)), replace=False)
    return [options[i] for i in chosen]


def _thresholds(
    F: Formula, n_tasks: int, held_out: bool, config: Mapping, rng: np.random.Generator
) -> list[float]:
    """One threshold per task, then the gain objective. Unused tasks get a training value."""
    train = config["train_thresholds"]
    b = [float(train[0])] * n_tasks
    used = sorted(F.variables())
    values = [*train, config["held_out_threshold"]] if held_out else train
    for i in used:
        b[i] = float(rng.choice(values))
    if held_out:
        b[int(rng.choice(used))] = float(config["held_out_threshold"])
    return [*b, float(config["gain_threshold"])]


def _entries(
    structures: list[Formula], split: str, config: Mapping, rng: np.random.Generator
) -> list[dict]:
    entries = []
    # Validation and test see each formula with and without the held-out threshold.
    variants = (False,) if split == "train" else (False, True)
    for env, n_tasks in ENV_TASKS:
        for structure in structures:
            if len(structure.variables()) > n_tasks:
                continue
            count = None if split == "train" else config["placements"]
            for F in _placements(structure, n_tasks, count, rng):
                for held_out, delta in itertools.product(variants, config["deltas"]):
                    if env == "parity":
                        if held_out:
                            continue
                        b = [PARITY_THRESHOLD] * n_tasks + [float(config["gain_threshold"])]
                    else:
                        b = _thresholds(F, n_tasks, held_out, config, rng)
                    query = {"formula": formula_to_dict(F), "b": b, "delta": float(delta)}
                    entries.append({"env": env, "n_tasks": n_tasks, "queries": [query]})
    return entries


def _query_sets(singles: list[dict], count: int, rng: np.random.Generator) -> list[dict]:
    """Sets of 2 or 3 simultaneous queries from one environment."""
    sets = []
    for k in range(count):
        env, n_tasks = ENV_TASKS[k % len(ENV_TASKS)]
        pool = [e for e in singles if (e["env"], e["n_tasks"]) == (env, n_tasks)]
        chosen = rng.choice(len(pool), size=int(rng.integers(2, 4)), replace=False)
        queries = [pool[i]["queries"][0] for i in chosen]
        sets.append({"env": env, "n_tasks": n_tasks, "queries": queries})
    return sets


def _test_higher_order(config: Mapping, rng: np.random.Generator) -> list[Formula]:
    higher = []
    for n, count in config["test_higher_order"].items():
        structures = monotone_structures(int(n))
        chosen = sorted(rng.choice(len(structures), size=count, replace=False))
        higher += [structures[i] for i in chosen]
    return higher


def build_probe(directory: Path, config: Mapping) -> str:
    """Order-5 structures outside the test split, for the M3 decision report only."""
    used = {
        canonical_key(F) for F in _test_higher_order(config, np.random.default_rng(config["seed"]))
    }
    unused = [F for F in monotone_structures(5) if canonical_key(F) not in used]
    rng = np.random.default_rng(config["seed"] + 1)
    chosen = sorted(rng.choice(len(unused), size=config["probe_structures"], replace=False))
    entries = _entries([unused[i] for i in chosen], "probe", config, rng)
    return write_split(directory, "probe", entries)


def build_splits(directory: Path, config: Mapping) -> dict[str, str]:
    """Write the three split files; returns their SHA-256 digests."""
    rng = np.random.default_rng(config["seed"])
    higher = _test_higher_order(config, rng)
    splits = {
        "train": _entries(list(TRAIN_STRUCTURES), "train", config, rng),
        "val": _entries(list(VAL_STRUCTURES), "val", config, rng),
        "test": _entries([*TEST_ORDER_3, *higher], "test", config, rng),
    }
    splits["test"] += _query_sets(splits["test"], config["test_query_sets"], rng)
    return {name: write_split(directory, name, entries) for name, entries in splits.items()}
