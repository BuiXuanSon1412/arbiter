"""Query splits for many goals (docs/plan_8_goals.md), with rules drawn at random.

Every monotone rule cannot be listed beyond about 5 goals, so higher-order rules are
sampled. There is no test split: these files answer one development question.
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from arbiter.logic.canonical import canonical_key
from arbiter.logic.formula import And, Atom, Formula, Or, formula_from_dict, formula_to_dict
from arbiter.logic.splits import (
    TRAIN_STRUCTURES,
    VAL_STRUCTURES,
    _placements,
    _thresholds,
    load_split,
    monotone_structures,
    write_split,
)

LISTABLE = 5  # up to this many goals every monotone rule can be listed


@functools.cache
def _listed(k: int) -> tuple[Formula, ...]:
    return tuple(monotone_structures(k))


def random_structure(k: int, rng: np.random.Generator) -> Formula:
    """A random monotone rule on goals 0..k-1 that depends on all of them.

    Up to 5 goals, drawn evenly from all of them (up to renaming goals). Beyond that, an OR
    of AND clauses: each rule first draws a clause size, and its clauses have that size or
    one more, so that they rarely absorb each other. Not uniform.
    """
    if k <= LISTABLE:
        rules = _listed(k)
        return rules[int(rng.integers(len(rules)))]
    while True:
        size = int(rng.integers(1, k))
        clauses = set()
        for _ in range(int(rng.integers(1, 2 * k + 1))):
            width = size + int(rng.integers(0, 2))
            clauses.add(tuple(sorted(rng.choice(k, width, replace=False).tolist())))
        terms = [And(*[Atom(i) for i in c]) if len(c) > 1 else Atom(c[0]) for c in sorted(clauses)]
        F = terms[0] if len(terms) == 1 else Or(*terms)
        if len(F.variables()) == k:
            return F


def _entries(rules: list[Formula], variants, config: Mapping, rng) -> list[dict]:
    n = config["n_tasks"]
    entries = []
    for F in rules:
        for held_out, delta in itertools.product(variants, config["deltas"]):
            b = _thresholds(F, n, held_out, config, rng)
            query = {"formula": formula_to_dict(F), "b": b, "delta": float(delta)}
            entries.append({"env": "corr_mdp", "n_tasks": n, "queries": [query]})
    return entries


def build_random_splits(directory: Path, config: Mapping) -> dict[str, str]:
    """Write train, val and probe; returns their SHA-256 digests."""
    directory, n = Path(directory), config["n_tasks"]
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config["seed"])
    train, val = [], []
    for structure in TRAIN_STRUCTURES:
        count = config["train_placements"][len(structure.variables())]
        train += _placements(structure, n, count, rng)
    for structure in VAL_STRUCTURES:
        val += _placements(structure, n, config["val_placements"], rng)

    probe = []
    for k, count in config["probe_rules"].items():
        found: dict[str, Formula] = {}
        while len(found) < count:
            F = random_structure(int(k), rng)
            found.setdefault(canonical_key(F), F)
        for F in found.values():
            probe += _placements(F, n, 1, rng)

    splits = {
        "train": _entries(train, (False,), config, rng),
        "val": _entries(val, (False, True), config, rng),
        "probe": _entries(probe, (False, True), config, rng),
    }
    return {name: write_split(directory, name, entries) for name, entries in splits.items()}


def build_fresh_probe(directory: Path, config: Mapping, old: Path) -> dict[str, str]:
    """Training and validation copied from `old`, with a probe of rules that `old` never uses.

    Returns the SHA-256 digests. Two rules count as the same if they differ only in which goals
    they name.
    """
    directory, n = Path(directory), config["n_tasks"]
    directory.mkdir(parents=True, exist_ok=True)
    kept = {
        name: load_split(old, name, phase="train" if name == "train" else "val")
        for name in ("train", "val")
    }
    used = {
        canonical_key(formula_from_dict(q["formula"]))
        for entries in (*kept.values(), load_split(old, "probe", phase="val"))
        for entry in entries
        for q in entry["queries"]
    }
    rng, probe = np.random.default_rng(config["seed"]), []
    for k, count in config["probe_rules"].items():
        if k <= LISTABLE:
            left = sum(canonical_key(F) not in used for F in _listed(k))
            if count > left:
                raise ValueError(f"only {left} fresh rules on {k} goals are left, not {count}")
        found: dict[str, Formula] = {}
        while len(found) < count:
            F = random_structure(k, rng)
            if canonical_key(F) not in used:
                found.setdefault(canonical_key(F), F)
        for F in found.values():
            probe += _placements(F, n, 1, rng)
    splits = kept | {"probe": _entries(probe, (False, True), config, rng)}
    return {name: write_split(directory, name, entries) for name, entries in splits.items()}
