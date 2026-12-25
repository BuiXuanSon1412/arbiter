"""Hashed query split files, with the test split locked outside the test phase."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

SPLITS = ("train", "val", "test")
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
    data = (Path(directory) / f"{name}.json").read_bytes()
    expected = (Path(directory) / f"{name}.json.sha256").read_text().strip()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for split {name!r}")
    return json.loads(data)
