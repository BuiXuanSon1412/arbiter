"""Write the 8-goal query splits once. Prints counts and hashes only.

PYTHONPATH=. python scripts/make_eight_splits.py
PYTHONPATH=. python scripts/make_eight_splits.py --fresh   # new probe rules, same training
"""

import argparse
from pathlib import Path

import yaml

from arbiter.logic.random_splits import build_fresh_probe, build_random_splits

ROOT = Path(__file__).parents[1]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true")
    fresh = parser.parse_args().fresh
    recipe = ROOT / "configs/experiment" / ("eight_fresh.yaml" if fresh else "eight.yaml")
    config = yaml.safe_load(recipe.read_text())["splits"]
    directory = ROOT / config["directory"]
    if any(directory.glob("*.sha256")):
        raise SystemExit(f"{directory} already holds splits; changing them needs approval")
    if fresh:
        digests = build_fresh_probe(directory, config, ROOT / "splits8")
    else:
        digests = build_random_splits(directory, config)
    for name, digest in digests.items():
        print(f"{name}: sha256 {digest}")
