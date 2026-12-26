"""Generate the query splits. Prints counts and hashes only, never test queries."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from arbiter.logic.splits import build_probe, build_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--probe", action="store_true", help="write only the probe set")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())["splits"]
    directory = Path(config["directory"])
    if args.probe:
        if (directory / "probe.json.sha256").exists():
            raise SystemExit("the probe set already exists")
        print(f"probe: sha256 {build_probe(directory, config)}")
        return
    if any(directory.glob("*.sha256")):
        raise SystemExit(f"{directory} already holds splits; changing them needs approval")
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest in build_splits(directory, config).items():
        print(f"{name}: sha256 {digest}")


if __name__ == "__main__":
    main()
