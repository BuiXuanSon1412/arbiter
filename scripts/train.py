"""python scripts/train.py env=corr_mdp method=arbiter_anchored seed=0 [key=value ...]"""

import sys
from pathlib import Path

import pandas as pd

from arbiter.eval.runs import load_config, train

ROOT = Path(__file__).parents[1]

if __name__ == "__main__":
    run = train(load_config(ROOT / "configs", sys.argv[1:]), ROOT / "splits", ROOT / "results")
    metrics = pd.read_parquet(run / "metrics.parquet")
    print(run)
    print(f"risk MAE on {len(metrics)} training specifications: {metrics.risk_error.mean():.4f}")
