"""Seconds per training iteration of the 8-goal methods, on one device. Trains nothing kept.

PYTHONPATH=. python scripts/time_eight.py --method joint_mmd --device cuda
"""

import argparse
import time
from pathlib import Path

import torch

from arbiter.eval.runs import build_model, load_config

ROOT = Path(__file__).parents[1]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=["arbiter_anchored", "joint_mmd"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    torch.set_num_threads(1)
    settings = ["env=corr_mdp8", f"method={args.method}", "seed=0", "config.batch_size=1024"]
    settings.append(f"config.device={args.device}")
    if args.method == "arbiter_anchored":
        settings.append("config.rule_loss=1.0")
    model = build_model(load_config(ROOT / "configs", settings), ROOT / "splits8")
    model.train(20)  # warm-up
    start = time.time()
    model.train(20 + args.iterations, start=20)
    per = (time.time() - start) / args.iterations
    print(
        f"{args.method} {args.device}: {per:.3f} s/iteration, "
        f"{per * 20_000 / 3600:.1f} h for 20,000 iterations",
        flush=True,
    )
