"""The 8-goal test (docs/plan_8_goals.md): blocks against the joint return critic.

Fixed before any run. Every saved policy is told each limit in DELTAS, with sampled and greedy
actions, and simulated for 10,000 episodes per query and setting. Only single queries that some
policy can satisfy (computed exactly) are used. A query is broken if the estimated risk is above
its limit. Per seed, the best mean reward with at most a given share of rules broken is taken,
mixing settings across rules.

Decision, on the probe rules: blocks are ahead at a rate only if they reach it on all 5 seeds
and, over the seeds where the joint critic reaches it too, their reward minus its reward has a
95% interval above zero (with fewer than 2 such seeds, they are ahead). A seed that cannot reach
a rate counts against that method. Blocks are "ahead" only if ahead at both 20% and 30%.

PYTHONPATH=. python scripts/m3_eight.py --feasible
PYTHONPATH=. python scripts/m3_eight.py --methods arbiter_anchored --seeds 0 1 2 3 4
PYTHONPATH=. python scripts/m3_eight.py --report

Add --fresh for the repeat on fresh rules with the fixed rule reader, for both methods
(docs/plan_8_goals_repeat.md). The evaluation and the decision rule are the same.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import t as student

from arbiter.envs.corr_mdp import corr_mdp
from arbiter.eval.optimum import min_failure_probability
from arbiter.eval.rollout import stream_rng
from arbiter.eval.runs import load_run, split_queries
from arbiter.eval.simulate import clopper_pearson, simulate_settings
from arbiter.eval.tradeoff import best_reward

ROOT = Path(__file__).parents[1]
SPLITS, RUNS = ROOT / "splits8", ROOT / "results" / "m3_eight"
ENV = {"name": "corr_mdp", "n_tasks": 8, "rho": 0.5, "kappa": 0.5, "horizon": 4}
METHODS = {"arbiter_anchored": "blocks", "joint_mmd": "joint return critic"}
SEEDS = range(5)
PHASES = ("val", "probe")
DELTAS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0)  # training used 0.05, 0.1 and 0.2
TARGETS = (0.1, 0.2, 0.3)
DECIDING = (0.2, 0.3)
EPISODES = 10_000
FRESH = False
FIX = {"rule_pool": "mean", "rule_norm": True, "rule_rewrites": 10}  # the repeat, both methods


def use_fresh():
    """Switch to the repeat: its own splits and results."""
    global SPLITS, RUNS, FRESH
    SPLITS, RUNS, FRESH = ROOT / "splits8_fresh", ROOT / "results" / "m3_eight_fresh", True


def check_settings(cfg):
    """The repeat only counts runs trained as planned."""
    wanted = {"batch_size": 1024} | FIX
    wrong = {k: cfg["config"].get(k) for k, v in wanted.items() if cfg["config"].get(k) != v}
    if cfg["iterations"] != 20_000:
        wrong["iterations"] = cfg["iterations"]
    if wrong:
        raise SystemExit(f"this run was not trained as planned: {wrong}")


def queries(phase):
    return [entry[0] for entry in split_queries(SPLITS, phase, "val", ENV)]


def satisfiable(phase):
    """Indices of the queries some policy can satisfy. Exact, slow at 8 goals, so cached."""
    path = RUNS / f"satisfiable_{phase}.json"
    if path.exists():
        return json.loads(path.read_text())
    mdp = corr_mdp(ENV["rho"], ENV["kappa"], ENV["horizon"], ENV["n_tasks"]).arrays()
    bits = (np.arange(2**8)[:, None] >> np.arange(8)) & 1
    todo, low = queries(phase), []
    for start in range(0, len(todo), 24):
        part = todo[start : start + 24]
        tables = np.array([q.F.evaluate(bits) for q in part])
        low += list(min_failure_probability(mdp, tables, np.array([q.b[:8] for q in part])))
        print(f"{phase}: {len(low)} of {len(todo)}", flush=True)
    keep = [k for k, (q, p) in enumerate(zip(todo, low, strict=True)) if p <= q.delta + 1e-9]
    RUNS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(keep))
    return keep


def path(method, seed, phase):
    return RUNS / f"{method}_s{seed}_{phase}.parquet"


def run_folder(method, seed):
    found = sorted(RUNS.glob(f"corr_mdp_{method}_s{seed}_*/model.pt"))
    if not found:
        raise SystemExit(f"no finished run of {method} seed {seed} in {RUNS}")
    run = found[-1].parent
    if FRESH:
        check_settings(yaml.safe_load((run / "config.yaml").read_text()))
    return run


def evaluate(method, seed, phase, episodes=EPISODES, limit=None):
    _, model = load_run(run_folder(method, seed), SPLITS)
    todo = queries(phase)
    rows = []
    for k in satisfiable(phase)[:limit]:
        query = todo[k]
        for greedy in (False, True):
            rng = stream_rng("val", seed, k, int(greedy))  # the same for both methods
            risk, reward = simulate_settings(
                model, query, DELTAS, greedy=greedy, episodes=episodes, rng=rng
            )
            rows += [
                (k, greedy, told, query.delta, x, r)
                for told, x, r in zip(DELTAS, risk, reward, strict=True)
            ]
    return pd.DataFrame(rows, columns=["query", "greedy", "told", "delta", "risk", "reward"])


def points(data):
    """One point per setting: share of rules broken, share surely broken, reward."""
    low, _ = clopper_pearson(np.round(data.risk * EPISODES), EPISODES)
    data = data.assign(over=data.risk > data.delta, surely=low > data.delta)
    return data.groupby(["greedy", "told"])[["over", "surely", "reward"]].mean()


def interval(x):
    half = student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - half, x.mean() + half


def ahead(blocks, joint):
    """The decision at one rate, from the best reward per seed (NaN: rate not reached)."""
    if not np.isfinite(blocks).all():
        return False
    both = np.isfinite(joint)
    return both.sum() < 2 or interval((blocks - joint)[both])[0] > 0


def report():
    lines = [
        "# The 8-goal test" + (", repeated on fresh rules" if FRESH else ""),
        "",
        "Generated by `scripts/m3_eight.py`; do not edit. Protocol and decision rule: see the "
        "script, fixed before the runs. Mean over 5 seeds with a 95% t interval.",
        "",
    ]
    if FRESH:
        lines += [
            "Both methods use the fixed rule reader. The first test, without it, is in "
            "`results/m3_eight/report.md`. Validation rules are the same as in the first test; "
            "only the probe rules are fresh.",
            "",
        ]

    def cell(x):
        x = x[np.isfinite(x)]
        if len(x) < 5:
            return f"not reached on {5 - len(x)} of 5"
        low, high = interval(x)
        return f"{x.mean():.2f} ±{(high - low) / 2:.2f}"

    decision = {}
    for phase in ("probe", "val"):
        seeds = {m: [points(pd.read_parquet(path(m, s, phase))) for s in SEEDS] for m in METHODS}
        lines += [f"## {phase}: {len(satisfiable(phase))} satisfiable queries", ""]
        for column, title in (("over", "broken"), ("surely", "broken beyond simulation noise")):
            best = {
                m: np.array([[best_reward(p[column], p.reward, t) for t in TARGETS] for p in ps])
                for m, ps in seeds.items()
            }
            lines += [f"Best reward with at most this share of rules {title}:", ""]
            lines += ["| method | " + " | ".join(f"{t:g}" for t in TARGETS) + " |"]
            lines += ["|---" * (len(TARGETS) + 1) + "|"]
            for m, x in best.items():
                lines += [f"| {METHODS[m]} | " + " | ".join(cell(v) for v in x.T) + " |"]
            difference = best["arbiter_anchored"] - best["joint_mmd"]
            lines += [
                "| blocks minus joint | " + " | ".join(cell(v) for v in difference.T) + " |",
                "",
            ]
            if phase == "probe" and column == "over":
                for t in DECIDING:
                    i = TARGETS.index(t)
                    decision[t] = ahead(best["arbiter_anchored"][:, i], best["joint_mmd"][:, i])
    verdict = "AHEAD" if all(decision.values()) else "NOT AHEAD"
    rates = ", ".join(f"{t:.0%}: {'yes' if x else 'no'}" for t, x in decision.items())
    lines += ["## Decision", "", f"Blocks are **{verdict}** ({rates}).", ""]
    (RUNS / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feasible", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--methods", nargs="+", default=[], choices=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--fresh", action="store_true", help="the repeat on fresh rules")
    args = parser.parse_args()
    if args.fresh:
        use_fresh()
    if args.feasible:
        for phase in PHASES:
            print(f"{phase}: {len(satisfiable(phase))} satisfiable", flush=True)
    for seed in args.seeds:
        for method in args.methods:
            for phase in PHASES:
                if not path(method, seed, phase).exists():
                    evaluate(method, seed, phase).to_parquet(path(method, seed, phase))
                    print(f"done {method} seed {seed} {phase}", flush=True)
    if args.report:
        report()
