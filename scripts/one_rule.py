"""Can each method learn to act on a single rule? Training on one fixed specification.

One rule, its thresholds and limit, and the gain-only preference; everything else is the M3
training setup, for ARBITER and the direct query critic. Progress is measured exactly against
the best any policy can do (arbiter.eval.optimum.max_return_within).

Fixed before any run:
- rules: from the training split, among rules some policy can satisfy, that a uniform random
  policy breaks (these need care: their best gain return within the limit is below 4, while
  the other training rules allow more than 7), one of each shape (single, and, or, three
  tasks), drawn with seed 0;
- a run succeeds if, at the end, the sampled actor keeps the limit and earns at least 90% of
  the best return within it;
- a method can learn a single rule if at least 2 of 3 seeds succeed on at least 3 of 4 rules.

python scripts/one_rule.py --benchmark 200    # projected time, trains nothing to keep
python scripts/one_rule.py --workers 8        # run; the same command resumes
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from arbiter.algo.neural import NeuralArbiter, NeuralConfig  # noqa: E402
from arbiter.baselines.query_critic import QueryCritic  # noqa: E402
from arbiter.eval.optimum import max_return_within  # noqa: E402
from arbiter.eval.rollout import exact_return_law  # noqa: E402
from arbiter.eval.runs import (  # noqa: E402
    make_mdp,
    save_checkpoint,
    split_queries,
    true_risk,
)

OUT = ROOT / "results" / "m3_diagnosis" / "one_rule"
METHODS = ("arbiter_anchored", "query_critic")
SHAPES = ("single", "and", "or", "three tasks")
ITERATIONS = 20_000  # as in the M3 runs
EVERY = 1000
TOL = 1e-9


def environment(method):
    cfg = yaml.safe_load((ROOT / "configs" / "method" / f"{method}.yaml").read_text())
    env = yaml.safe_load((ROOT / "configs" / "env" / "corr_mdp.yaml").read_text())
    return cfg, env


def shape(F, n):
    tasks = sorted(F.variables())
    if len(tasks) != 2:
        return {1: "single", 3: "three tasks"}.get(len(tasks))
    bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    return "and" if F.evaluate(bits).mean() < 0.5 else "or"


def choose_rules(env):
    """One training rule of each shape, as fixed in the module docstring."""
    n = env["n_tasks"]
    mdp = make_mdp(env)
    entries = split_queries(ROOT / "splits", "train", "train", env)
    queries = [q[0] for q in entries if len(q) == 1]
    bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    tables = np.array([q.F.evaluate(bits) for q in queries])
    b = np.array([q.b[:n] for q in queries])
    best = max_return_within(mdp, tables, b, np.array([q.delta for q in queries]))

    def uniform(t, states, slack):
        return np.full((len(states), mdp.prob.shape[1]), 1 / mdp.prob.shape[1])

    rng = np.random.default_rng(0)
    chosen = []
    for wanted in SHAPES:
        pool = [
            i
            for i, q in enumerate(queries)
            if shape(q.F, n) == wanted and best[i] >= 1.5  # NaN (infeasible) fails
        ]
        for i in rng.permutation(pool):
            q = queries[i]
            law = exact_return_law(mdp, uniform, np.array(q.b))
            if true_risk(law, q) > q.delta + TOL:
                chosen.append((wanted, q, float(best[i])))
                break
        else:
            raise ValueError(f"no training rule of shape {wanted!r} qualifies")
    return chosen


def build(method, query, seed, device):
    """The M3 model for one rule, with every training specification fixed to it."""
    cfg, env = environment(method)
    mdp, n = make_mdp(env), env["n_tasks"]
    config = NeuralConfig(**{**(cfg.get("config") or {}), "device": device, "gain_fraction": 1.0})
    kwargs = {"thresholds": env["thresholds"], "seed": seed, "config": config}
    if cfg["kind"] == "query_critic":
        model = QueryCritic(mdp, [query], **kwargs)
    else:
        model = NeuralArbiter(mdp, [query], order=cfg["order"], **kwargs)
    # Tasks outside the rule must not count as gain.
    gain = np.zeros(model.d)
    gain[n] = 1.0
    model._gain = gain

    def specs(size):
        return (
            np.tile(gain, (size, 1)),
            np.tile(np.array(query.b, dtype=float), (size, 1)),
            np.full(size, query.delta),
        )

    model._draw_specs = specs
    return model


def measure(model, query):
    """Exact risk and return of the actor now, with the critic's and multiplier's values."""
    gain, b = model.gain, np.array(query.b, dtype=float)
    row = {}
    for name, greedy in (("sampled", False), ("greedy", True)):
        law = exact_return_law(model.mdp, model.batch_policy(gain, query, greedy=greedy), b)
        row[f"risk_{name}"] = true_risk(law, query)
        row[f"return_{name}"] = float(law[1] @ (law[0] @ gain))
    row["risk_estimate"] = model.initial_risk(gain, query)
    with torch.no_grad():
        context = torch.cat(
            [
                model._tensor(gain[None]),
                model.encoder(query.F, model._tensor(b[None])),
                model._tensor(np.array([[query.delta]])),
            ],
            dim=1,
        )
        row["multiplier"] = float(model.multiplier(context)[0])
    return row


def run_job(job):
    """One method, rule and seed; finished jobs are skipped and unfinished ones resumed."""
    method, rule, query, best, seed, args = job
    name = f"{method}_{rule.replace(' ', '_')}_s{seed}"
    final = args.out / f"{name}.parquet"
    if final.exists():
        return name
    torch.set_num_threads(1)
    model = build(method, query, seed, args.device)
    checkpoint, partial = args.out / f"{name}.pt", args.out / f"{name}.partial.parquet"
    rows, done, before = [], 0, 0.0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_training_state(saved["model"])
        done, before = saved["done"], saved["seconds"]
        rows = pd.read_parquet(partial).query("iteration <= @done").to_dict("records")
    start = time.time()

    def record(iteration):
        rows.append(
            {"method": method, "rule": rule, "seed": seed, "iteration": iteration}
            | {"delta": query.delta, "best_return": best}
            | measure(model, query)
        )

    def save(iteration):
        record(iteration)
        pd.DataFrame(rows).to_parquet(partial)
        save_checkpoint(checkpoint, model, iteration, before + time.time() - start)

    model.train(args.iterations, start=done, every=EVERY, checkpoint=save)
    record(args.iterations)
    pd.DataFrame(rows).to_parquet(final)
    checkpoint.unlink(missing_ok=True)
    partial.unlink(missing_ok=True)
    return name


def report(data, rules, seeds):
    last = data[data.iteration == data.iteration.max()].copy()
    last["success"] = (last.risk_sampled <= last.delta + TOL) & (
        last.return_sampled >= 0.9 * last.best_return
    )
    lines = [
        "# Training on a single rule",
        "",
        f"Generated by `scripts/one_rule.py`: {int(data.iteration.max())} iterations, "
        f"{len(seeds)} seeds. Sampled actor, exact evaluation.",
        "Success: keeps the limit and earns at least 90% of the best return within it.",
        "",
        "## Rules",
        "",
    ]
    lines += [f"- {r}: {q.F!r}, thresholds {q.b[:5]}, limit {q.delta}" for r, q, _ in rules]
    lines += [
        "",
        "## Final",
        "",
        "| rule | method | succeeded | risk (limit) | return (best) | greedy risk, return |"
        " critic estimate | multiplier |",
        "|---|---|---|---|---|---|---|---|",
    ]
    passed = {m: 0 for m in METHODS}
    for rule, query, best in rules:
        for method in METHODS:
            part = last[(last.rule == rule) & (last.method == method)]
            won = int(part.success.sum())
            passed[method] += won >= 2
            mean = part.mean(numeric_only=True)
            lines.append(
                f"| {rule} | {method} | {won} of {len(part)} "
                f"| {mean.risk_sampled:.3f} ({query.delta}) "
                f"| {mean.return_sampled:.2f} ({best:.2f}) "
                f"| {mean.risk_greedy:.3f}, {mean.return_greedy:.2f} "
                f"| {mean.risk_estimate:.3f} | {mean.multiplier:.2f} |"
            )
    lines += ["", "## Verdict", ""]
    for method, count in passed.items():
        if len(seeds) == 3:
            verdict = "can" if count >= 3 else "cannot"
            lines.append(f"- {method}: {verdict} learn a single rule ({count} of 4 rules).")
        else:
            lines.append(f"- {method}: no verdict; the pass mark needs 3 seeds.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--benchmark", type=int, metavar="N", help="time N iterations only")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    rules = choose_rules(environment(METHODS[0])[1])
    for rule, q, best in rules:
        print(f"{rule}: {q.F!r} b={q.b[:5]} delta={q.delta} best={best:.2f}", flush=True)
    n_jobs = len(METHODS) * len(rules) * len(args.seeds)

    if args.benchmark:
        torch.set_num_threads(1)
        seconds = 0.0
        for method in METHODS:
            model = build(method, rules[-1][1], 0, args.device)
            start = time.time()
            model.train(args.benchmark)
            seconds += time.time() - start
        each = seconds / len(METHODS) * args.iterations / args.benchmark
        hours = each * n_jobs / args.workers / 3600
        print(
            f"{args.device}: {each / 60:.0f} min per run, {n_jobs} runs, about {hours:.1f} h "
            f"with {args.workers} workers if they do not slow each other"
        )
        return

    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (method, rule, query, best, seed, args)
        for seed in args.seeds
        for rule, query, best in rules
        for method in METHODS
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        running = [pool.submit(run_job, job) for job in jobs]
        for count, done in enumerate(as_completed(running), 1):
            print(f"{count}/{n_jobs} {done.result()} done", flush=True)
    names = [f"{m}_{r.replace(' ', '_')}_s{s}" for m, r, _, _, s, _ in jobs]
    data = pd.concat([pd.read_parquet(args.out / f"{x}.parquet") for x in names])
    (args.out / "report.md").write_text(report(data, rules, args.seeds), encoding="utf-8")
    print((args.out / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
