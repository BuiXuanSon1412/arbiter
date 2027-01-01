"""Train, build the library and evaluate val and probe for several methods and seeds.

python scripts/run_seeds.py env=corr_mdp --methods arbiter_anchored query_critic --seeds 0 1 2 3 4

Safe to start again after an interruption: finished steps are skipped and training resumes
from its last checkpoint. The test split is never touched.
"""

import argparse
import time
from pathlib import Path

from arbiter.eval.runs import build_library, evaluate, find_run, load_config, train

ROOT = Path(__file__).parents[1]
SPLITS, RESULTS = ROOT / "splits", ROOT / "results"


def say(message: str) -> None:
    print(f"{time.strftime('%F %T')} {message}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", nargs="+", help="env=... and optional key=value overrides")
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--splits", type=Path, default=SPLITS)
    parser.add_argument("--train-only", action="store_true", help="skip library and evaluation")
    args = parser.parse_args()
    # Seeds first: an early stop still leaves every method with the same seeds.
    for seed in args.seeds:
        for method in args.methods:
            settings = [*args.settings, f"method={method}", f"seed={seed}"]
            cfg = load_config(ROOT / "configs", settings)
            run = find_run(cfg, args.results)
            if run is None or not (run / "metrics.parquet").exists():
                say(f"train {method} seed {seed}")
                run = train(cfg, args.splits, args.results, resume=run)
            if args.train_only:
                say(f"done {run.name}")
                continue
            if not (run / "library.npz").exists():
                say(f"library {run.name}")
                build_library(run, args.splits, episodes=args.episodes, order=None, zeta=0.05)
            for phase in ("val", "probe"):
                if not (run / f"eval_{phase}.parquet").exists():
                    say(f"evaluate {phase} {run.name}")
                    evaluate(run, args.splits, phase=phase)
            say(f"done {run.name}")
    say("all done")
