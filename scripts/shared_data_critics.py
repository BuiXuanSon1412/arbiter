"""M3 task B2: the moment critic and the query critic on one policy and one dataset.

The actor of one finished run is frozen. One dataset of transitions is collected with it and
both critics are trained on identical minibatches from that dataset, then measured on the
same augmented states. No actor, multiplier, gate, split or test query is touched.

python scripts/shared_data_critics.py --benchmark 200     # time it first
python scripts/shared_data_critics.py                     # 3 seeds, at most 5 hours
python scripts/shared_data_critics.py --seeds 0 1 2 3 4   # adds two seeds to the same data

Running the same command again resumes from the checkpoints.
"""

import argparse
import dataclasses
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))

import diagnose_critic as dc  # noqa: E402
import m3_report  # noqa: E402

from arbiter.algo.neural import NeuralArbiter, NeuralConfig, _Replay  # noqa: E402
from arbiter.algo.preferences import draw_preferences  # noqa: E402
from arbiter.baselines.query_critic import QueryCritic  # noqa: E402
from arbiter.eval import runs  # noqa: E402
from arbiter.eval.rollout import stream_rng  # noqa: E402

ROOT = Path(__file__).parents[1]
KINDS = ("arbiter_anchored", "query_critic")
ORDER = 3
CHUNK = 15  # specifications per saved part of the evaluation
# Streams of `stream_rng("train", seed, ...)` that nothing else uses.
DATA_STREAM, BATCH_STREAM = 5, 11


class _Evaluating:
    """A critic learning the value of a frozen policy from a fixed dataset."""

    frozen: NeuralArbiter

    def _collect(self) -> None:
        pass

    def _update_actor_and_multiplier(self, parts) -> None:
        pass

    def _next_probs(self, F, s2, slack2, t2, omega, delta, x2) -> torch.Tensor:
        policy = self.frozen
        embedding = policy.encoder(F, policy._tensor(slack2))
        x = policy._features(s2, slack2, t2, omega, embedding, delta)
        return torch.softmax(policy.actor(x), dim=1)

    def batch_policy(self, omega, query, greedy=False):
        return self.frozen.batch_policy(omega, query, greedy)


class FixedMoment(_Evaluating, NeuralArbiter):
    pass


class FixedQuery(_Evaluating, QueryCritic):
    pass


def load_policy(run: Path, device: str, splits: Path) -> NeuralArbiter:
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    cfg["config"] = {**cfg["config"], "device": device}
    model = runs.build_model(cfg, splits)
    model.load_state(torch.load(run / "model.pt", map_location=device))
    return model


def collect(policy: NeuralArbiter, transitions: int, *, seed: int) -> dict:
    """Episodes of the policy, with its training exploration, on random specifications."""
    policy.replay = _Replay(transitions, policy.d)
    policy.rng = stream_rng("train", seed, DATA_STREAM)
    while policy.replay.size < transitions:
        policy._collect()
    return {name: getattr(policy.replay, name).copy() for name in _Replay.ARRAYS}


def build_critic(kind, env, config, policy, data, seed, splits) -> NeuralArbiter:
    n = len(data["done"])
    cfg = NeuralConfig(**{**config, "replay_size": n})
    mdp, queries = runs.make_mdp(env), runs.training_queries(splits, env)
    kwargs = {"thresholds": env["thresholds"], "seed": seed, "config": cfg}
    if kind == "query_critic":
        model = FixedQuery(mdp, queries, **kwargs)
    else:
        model = FixedMoment(mdp, queries, order=ORDER, **kwargs)
    model.frozen = policy
    model.rng = stream_rng("train", seed, BATCH_STREAM)  # the same minibatches for both
    for name in _Replay.ARRAYS:
        getattr(model.replay, name)[:] = data[name]
    model.replay.size = n
    return model


class _Deadline(Exception):
    pass


def train_critic(model, iterations, folder, *, every, deadline=None) -> bool:
    """Train with checkpoints. False if the deadline stopped it, True when complete."""
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint, done = folder / "checkpoint.pt", 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state(saved["networks"])
        model._target.load_state_dict(saved["target"])
        model.critic_optimizer.load_state_dict(saved["optimizer"])
        model.rng.bit_generator.state = saved["rng"]
        done = saved["done"]

    def save(n: int) -> None:
        partial = checkpoint.with_suffix(".tmp")
        torch.save(
            {
                "done": n,
                "networks": model.state(),
                "target": model._target.state_dict(),
                "optimizer": model.critic_optimizer.state_dict(),
                "rng": model.rng.bit_generator.state,
            },
            partial,
        )
        partial.replace(checkpoint)
        if deadline is not None and time.time() > deadline:
            raise _Deadline

    if done >= iterations:
        return True
    try:
        model.train(iterations, start=done, every=every, checkpoint=save)
    except _Deadline:
        return False
    deadline = None  # finished: the last save must not stop anything
    save(iterations)
    return True


def evaluate(policy, critics, queries, omegas, *, first=0, residuals=None):
    """Errors of every critic on the states the frozen policy reaches.

    Exact values are computed once per specification and shared by all critics. `residuals`,
    if given, receives each critic's Bellman residuals.
    """
    basis = next((m.basis for (kind, _), m in critics.items() if kind == KINDS[0]), [])
    member = dc.members(basis, policy.d)
    groups = {key: dc.Groups() for key in critics}
    initial = []
    for number, (query, omega) in enumerate(zip(queries, omegas, strict=True)):
        spec = first + number
        layers = dc.reachable(
            policy.mdp, policy.batch_policy(omega, query), np.array(query.b, float)
        )

        def terminal(slack, F=query.F):
            return dc.terminal_values(F, member, slack)

        exact, _ = dc.backward(layers, terminal, policy.n_actions)
        gain_only = bool(np.array_equal(omega, policy.gain))
        for (kind, seed), model in critics.items():
            sets = basis if kind == KINDS[0] else []
            risk, estimate = dc.compare(
                model, sets, spec, omega, query, layers, exact, gain_only, groups[kind, seed]
            )
            initial.append((kind, seed, spec, risk, estimate, abs(estimate - risk)))
    columns = ["method", "seed", "spec", "risk_exact", "risk_estimate", "risk_error"]
    if residuals is not None:
        residuals |= {key: group.residual_table() for key, group in groups.items()}
    return (
        {key: group.table() for key, group in groups.items()},
        pd.DataFrame(initial, columns=columns),
    )


def specifications(env, policy, splits):
    """Every training query, with the preference draws of the seed-0 gate check."""
    queries = runs.training_queries(splits, env)
    rng = stream_rng("val", 0)
    picked = rng.choice(len(queries), len(queries), replace=False)
    omegas = draw_preferences(rng, len(picked), policy.gain, policy.config.gain_fraction)
    return [queries[i] for i in picked], omegas


def default_policy_run(env_name: str) -> Path:
    found = sorted((ROOT / "results").glob(f"{env_name}_arbiter_anchored_s0_*"))
    if not found:
        raise SystemExit("no finished arbiter_anchored seed-0 run; pass --policy-run")
    return found[-1]


def prepare(out: Path, args, splits: Path):
    """Settings, frozen policy and dataset, created once and then reused."""
    run = args.policy_run or default_policy_run("corr_mdp")
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    env, config = cfg["env"], {**cfg["config"], "device": args.device}
    settings = {
        "policy_run": run.name,
        "env": env,
        "config": dataclasses.asdict(NeuralConfig(**config)),
        "order": ORDER,
        "iterations": args.iterations,
        "transitions": args.transitions,
        "data_seed": 0,
    }
    settings = json.loads(json.dumps(settings))  # tuples become lists, as when reread
    record = out / "config.yaml"
    if record.exists():
        if yaml.safe_load(record.read_text()) != settings:
            raise SystemExit(f"{out} holds a run with other settings; use another --out")
    else:
        out.mkdir(parents=True, exist_ok=True)
        shutil.copytree(run, out / "policy", ignore=shutil.ignore_patterns("*.npz", "*.parquet"))
        record.write_text(yaml.safe_dump(settings, sort_keys=False))
        (out / "env.txt").write_text(runs._environment_report())
        runs._snapshot(out, "source.tar.gz")

    path = out / "dataset.npz"
    if not path.exists():
        print("collecting the dataset", flush=True)
        data = collect(load_policy(out / "policy", "cpu", splits), args.transitions, seed=0)
        np.savez_compressed(out / "dataset.tmp.npz", **data)
        (out / "dataset.tmp.npz").replace(path)
    with np.load(path) as stored:
        data = {name: stored[name] for name in stored.files}
    return env, config, load_policy(out / "policy", args.device, splits), data


def benchmark(args, splits: Path) -> None:
    """Time training and evaluation in a temporary folder and project the whole run."""
    with tempfile.TemporaryDirectory() as scratch:
        args.transitions = min(args.transitions, 100_000)
        env, config, policy, data = prepare(Path(scratch) / "b2", args, splits)
        critics, per_iteration = {}, {}
        for kind in KINDS:
            model = build_critic(kind, env, config, policy, data, 0, splits)
            model.train(5)  # warm-up
            start = time.time()
            model.train(args.benchmark)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            per_iteration[kind] = (time.time() - start) / args.benchmark
            critics[kind, 0] = model
            print(f"{kind}: {per_iteration[kind]:.4f} s per iteration", flush=True)
        queries, omegas = specifications(env, policy, splits)
        start = time.time()
        evaluate(policy, critics, queries[:2], omegas[:2])
        per_spec = (time.time() - start) / 2
        print(f"evaluation: {per_spec:.1f} s per specification for one seed")
        training = 3 * 20_000 * sum(per_iteration.values())
        # Exact values are shared, so three seeds cost less than three times one.
        evaluation = per_spec * len(queries) * 2
        print(
            f"device {args.device}: about {(training + evaluation) / 3600:.1f} hours for 3 seeds "
            "at 20,000 iterations (evaluation share is rough)"
        )


def report(out: Path, seeds: list[int], initial: pd.DataFrame) -> None:
    by_seed = initial.groupby(["method", "seed"]).risk_error.mean().unstack("method")
    gap = by_seed[KINDS[0]] - by_seed[KINDS[1]]
    mean, half = gap.mean(), 0.0
    if len(gap) > 1:
        half = m3_report.student.ppf(0.975, len(gap) - 1) * gap.std(ddof=1) / np.sqrt(len(gap))
    clear = len(gap) > 1 and abs(mean) > half
    lines = [
        "# M3 task B2: shared policy and data\n",
        "Generated by `scripts/shared_data_critics.py`; do not edit. Training queries only.\n",
        "## Risk MAE at initial states (the gate's quantity, under the frozen policy)\n",
        m3_report.markdown(
            ["seed", *KINDS, "difference"],
            [
                [s, *(f"{by_seed.loc[s, k]:.4f}" for k in KINDS), f"{gap[s]:.4f}"]
                for s in by_seed.index
            ],
        ),
        f"Mean difference (moment minus query critic): {m3_report.ci(gap, 4)}. The 95% interval "
        f"{'excludes' if clear else 'does not exclude'} zero over {len(seeds)} seeds.\n",
    ]
    note = (
        "Both critics are measured on the states the frozen policy reaches, weighted by visit "
        "probability, after training on identical minibatches. 'Relative' is total absolute "
        "error over total true probability.\n"
    )
    m3_report.critic_tables(lines, out, note)
    (out / "b2_tables.md").write_text("\n".join(lines))
    print(f"written {out / 'b2_tables.md'}")
    if not clear and len(seeds) < 5:
        print("the gap is not clear: run again with --seeds 0 1 2 3 4")


def main(args) -> None:
    splits = ROOT / "splits"
    if args.benchmark:
        return benchmark(args, splits)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    clock = out / "seconds.json"
    used = json.loads(clock.read_text()) if clock.exists() else 0.0
    start = time.time()
    env, config, policy, data = prepare(out, args, splits)

    def tick() -> None:
        clock.write_text(json.dumps(used + time.time() - start))

    queries, omegas = specifications(env, policy, splits)
    # Time one specification with untrained critics, to keep room for the evaluation.
    probe = {(k, 0): build_critic(k, env, config, policy, data, 0, splits) for k in KINDS}
    before = time.time()
    evaluate(policy, probe, queries[:1], omegas[:1])
    reserve = (time.time() - before) * len(queries) * max(1.0, 0.7 * len(args.seeds))
    deadline = start + args.hours * 3600 - used - reserve
    print(f"keeping {reserve / 60:.0f} minutes for the evaluation", flush=True)

    critics, finished = {}, []
    for seed in args.seeds:
        pair = {}
        for kind in KINDS:
            model = build_critic(kind, env, config, policy, data, seed, splits)
            folder = out / f"{kind}_s{seed}"
            complete = train_critic(
                model, args.iterations, folder, every=args.every, deadline=deadline
            )
            tick()
            if not complete:
                break
            pair[kind, seed] = model
            print(f"{kind} seed {seed}: trained", flush=True)
        if len(pair) < len(KINDS):
            print(f"time limit reached at seed {seed}; evaluating the finished seeds")
            break
        critics |= pair
        finished.append(seed)
    if not finished:
        raise SystemExit("no seed finished both critics within the time limit")

    parts = out / f"eval_s{''.join(map(str, finished))}"
    parts.mkdir(exist_ok=True)
    for first in range(0, len(queries), CHUNK):
        mark = parts / f"initial_{first:03d}.parquet"
        if mark.exists():
            continue
        residuals: dict = {}
        tables, initial = evaluate(
            policy,
            critics,
            queries[first : first + CHUNK],
            omegas[first : first + CHUNK],
            first=first,
            residuals=residuals,
        )
        for (kind, seed), table in tables.items():
            table.to_parquet(parts / f"critic_{kind}_s{seed}_{first:03d}.parquet")
            residuals[kind, seed].to_parquet(
                parts / f"residuals_{kind}_s{seed}_{first:03d}.parquet"
            )
        initial.to_parquet(mark)
        tick()
        print(f"evaluated {min(first + CHUNK, len(queries))}/{len(queries)}", flush=True)

    for old in [*out.glob("critic_*.parquet"), *out.glob("residuals_*.parquet")]:
        old.unlink()
    for kind, seed in critics:
        labels = {"run": out.name, "seed": seed, "method": kind}
        for name in ("critic", "residuals"):
            joined = pd.concat(
                pd.read_parquet(p) for p in sorted(parts.glob(f"{name}_{kind}_s{seed}_*.parquet"))
            )
            joined.assign(**labels).to_parquet(out / f"{name}_{kind}_s{seed}.parquet")
    initial = pd.concat(pd.read_parquet(p) for p in sorted(parts.glob("initial_*.parquet")))
    initial.to_parquet(out / "initial.parquet")
    report(out, finished, initial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-run", type=Path, help="run folder whose actor is frozen")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "m3_diagnosis" / "b2")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--iterations", type=int, default=20_000)
    parser.add_argument("--transitions", type=int, default=1_000_000)
    parser.add_argument("--every", type=int, default=500, help="iterations between checkpoints")
    parser.add_argument("--hours", type=float, default=5.0, help="total wall-clock limit")
    parser.add_argument("--benchmark", type=int, help="time this many iterations and stop")
    main(parser.parse_args())
