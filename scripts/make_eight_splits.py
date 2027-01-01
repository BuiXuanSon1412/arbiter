"""Write the 8-goal query splits once. Prints counts and hashes only.

PYTHONPATH=. python scripts/make_eight_splits.py
"""

from pathlib import Path

import yaml

from arbiter.logic.random_splits import build_random_splits

ROOT = Path(__file__).parents[1]

if __name__ == "__main__":
    config = yaml.safe_load((ROOT / "configs/experiment/eight.yaml").read_text())["splits"]
    directory = ROOT / config["directory"]
    if any(directory.glob("*.sha256")):
        raise SystemExit(f"{directory} already holds splits; changing them needs approval")
    for name, digest in build_random_splits(directory, config).items():
        print(f"{name}: sha256 {digest}")
