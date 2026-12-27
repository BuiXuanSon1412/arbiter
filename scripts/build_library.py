"""Freeze a policy library and run fresh certification episodes (README section 5.3)."""

import argparse
from pathlib import Path

from arbiter.eval.runs import build_library

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--order", type=int, help="default: the run's basis")
    parser.add_argument("--zeta", type=float, default=0.05)
    args = parser.parse_args()
    splits = Path(__file__).parents[1] / "splits"
    build_library(args.run, splits, episodes=args.episodes, order=args.order, zeta=args.zeta)
    print(args.run / "library.npz")
