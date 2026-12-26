"""Evaluate a run on a split. The test split is for M6 and can be evaluated once per run."""

import argparse
from pathlib import Path

from arbiter.eval.runs import EVAL_PHASES, evaluate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--phase", choices=EVAL_PHASES, required=True)
    args = parser.parse_args()
    table = evaluate(args.run, Path(__file__).parents[1] / "splits", phase=args.phase)
    if args.phase == "test":
        print(f"written: {args.run / 'eval_test.parquet'}")
    else:
        summary = table.groupby(["method", "mode"])[["refused", "violated", "value"]].mean()
        print(summary.to_string())
