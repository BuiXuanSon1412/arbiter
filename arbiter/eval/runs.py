"""Run records: training, the certification library and evaluation (README sections 3, 10).

A run folder holds config.yaml, metrics.parquet, history.parquet, git_sha.txt, env.txt,
model.pt, snapshots/ and, once built, library.npz and eval_<phase>.parquet.

history.parquet has one row per checkpoint: losses averaged since the previous one, and exact
progress on a few fixed training specifications. snapshots/ keeps the weights at every second
checkpoint and at the end.
"""

from __future__ import annotations

import dataclasses
import datetime
import platform
import subprocess
import tarfile
import time
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from arbiter.algo.library import bank_from_returns, sample_library
from arbiter.algo.neural import NeuralArbiter, NeuralConfig
from arbiter.algo.preferences import draw_preferences
from arbiter.baselines.fixed_basis import random_basis
from arbiter.baselines.joint_mmd import JointMMD
from arbiter.baselines.marginal_iqn import MarginalIQN
from arbiter.baselines.query_critic import QueryCritic
from arbiter.baselines.return_bank import ReturnBank, monotone_query_count
from arbiter.envs.corr_mdp import corr_mdp
from arbiter.envs.finite_mdp import MDPArrays
from arbiter.envs.parity import parity_bandit
from arbiter.envs.wrappers import failed
from arbiter.eval.rollout import BatchPolicy, exact_return_law, stream_rng
from arbiter.eval.simulate import simulate_return_law
from arbiter.logic.formula import Query, formula_from_dict
from arbiter.logic.splits import load_split
from arbiter.risk.certificate import certify_queries, hoeffding_radius
from arbiter.risk.features import TIE_TOL

Config = dict[str, Any]
EVAL_PHASES = ("val", "test", "probe")
SOURCES = ("arbiter", "scripts", "configs", "splits")
PROGRESS_SPECS = 10  # training specifications followed during training


def load_config(directory: Path, arguments: Sequence[str]) -> Config:
    """`env=... method=... seed=... key=value config.key=value`."""
    pairs = dict(a.split("=", 1) for a in arguments)
    env = yaml.safe_load((Path(directory) / "env" / f"{pairs.pop('env')}.yaml").read_text())
    name = pairs.pop("method")
    method = yaml.safe_load((Path(directory) / "method" / f"{name}.yaml").read_text())
    cfg = {"env": env, "method": name, "seed": int(pairs.pop("seed", 0))}
    cfg |= {"checkpoint_every": 500, **method}
    cfg["config"] = dict(cfg.get("config") or {})
    for key, value in pairs.items():
        target = cfg
        *parents, leaf = key.split(".")
        for parent in parents:
            target = target[parent]
        if target is not cfg["config"] and leaf not in target:
            raise ValueError(f"unknown setting {key!r}")
        target[leaf] = yaml.safe_load(value)
    return cfg


def make_mdp(env: Config) -> MDPArrays:
    if env["name"] == "parity":
        return parity_bandit().arrays()
    if env["name"] == "corr_mdp":
        keys = ("rho", "kappa", "horizon", "n_tasks")
        return corr_mdp(**{k: env[k] for k in keys}).arrays()
    raise ValueError(f"unknown environment {env['name']!r}")


def split_queries(splits: Path, name: str, phase: str, env: Config) -> list[list[Query]]:
    """One list of simultaneous queries per entry of the split that belongs to `env`."""
    return [
        [
            Query(formula_from_dict(q["formula"]), tuple(q["b"]), q["delta"])
            for q in entry["queries"]
        ]
        for entry in load_split(splits, name, phase=phase)
        if entry["env"] == env["name"] and entry["n_tasks"] == env["n_tasks"]
    ]


def training_queries(splits: Path, env: Config) -> list[Query]:
    return [q for entry in split_queries(splits, "train", "train", env) for q in entry]


def build_model(cfg: Config, splits: Path) -> NeuralArbiter:
    kwargs = {
        "thresholds": cfg["env"]["thresholds"],
        "seed": cfg["seed"],
        "config": NeuralConfig(**cfg["config"]),
    }
    mdp, queries = make_mdp(cfg["env"]), training_queries(splits, cfg["env"])
    if cfg["kind"] == "query_critic":
        return QueryCritic(mdp, queries, **kwargs)
    if cfg["kind"] == "joint_mmd":
        return JointMMD(mdp, queries, **kwargs)
    if cfg["kind"] == "marginal_iqn":
        return MarginalIQN(mdp, queries, bounds=cfg["bounds"], **kwargs)
    if cfg["kind"] == "arbiter_anchored":
        basis = None
        if cfg.get("random_basis"):
            tasks = {i for q in queries for i in q.F.variables()}
            basis = random_basis(tasks, cfg["order"], stream_rng("train", cfg["seed"], 2))
        return NeuralArbiter(mdp, queries, order=cfg["order"], basis=basis, **kwargs)
    raise ValueError(f"unknown method kind {cfg['kind']!r}")


def true_risk(law: tuple[np.ndarray, np.ndarray], query: Query) -> float:
    Z, p = law
    bits = failed(np.asarray(query.b, dtype=float) - Z).astype(int)
    return float(p @ query.F.evaluate(bits))


def round_up(b: Sequence[float], grid: Sequence[float], n_tasks: int) -> tuple[float, ...]:
    """Event thresholds rounded up to the grid; above it, failure is certain."""
    axis = np.sort(np.asarray(grid, dtype=float))
    index = np.searchsorted(axis, np.asarray(b[:n_tasks], dtype=float) - TIE_TOL)
    events = [float(axis[i]) if i < len(axis) else float("inf") for i in index]
    return (*events, *b[n_tasks:])


# ----- training -----


def _peak_memory_mb() -> float:
    """Peak resident memory of this process; NaN where the `resource` module is missing."""
    try:
        import resource
    except ImportError:  # Windows
        return float("nan")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _git_sha() -> str:
    root = Path(__file__).parents[2]
    try:

        def git(*args: str) -> str:
            return subprocess.run(
                ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
            ).stdout.strip()

        dirty = git("status", "--porcelain", "--", *SOURCES)
        return git("rev-parse", "HEAD") + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _environment_report() -> str:
    lines = [
        f"python {platform.python_version()}",
        platform.platform(),
        f"cuda {torch.cuda.get_device_name() if torch.cuda.is_available() else 'none'}",
    ]
    lines += sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())
    return "\n".join(lines) + "\n"


def _snapshot(run: Path, name: str) -> None:
    """Keep the code a run actually used when the commit alone does not identify it."""
    sha = _git_sha()
    with (run / "git_sha.txt").open("a") as f:
        f.write(sha + "\n")
    if sha.endswith("-dirty") or sha == "unknown":
        root = Path(__file__).parents[2]
        with tarfile.open(run / name, "w:gz") as tar:
            for source in SOURCES:
                tar.add(
                    root / source,
                    arcname=source,
                    filter=lambda f: None if "__pycache__" in f.name else f,
                )


def save_checkpoint(path: Path, model: NeuralArbiter, done: int, seconds: float) -> None:
    """Write beside the old checkpoint and swap, so an interruption cannot leave half a file."""
    partial = path.with_suffix(".tmp")
    torch.save({"done": done, "seconds": seconds, "model": model.training_state()}, partial)
    partial.replace(path)


def return_law(
    env: Config,
    model: NeuralArbiter,
    policy: BatchPolicy,
    b: Sequence[float],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """The exact law of the return, or, where `env` says to simulate, its frequencies."""
    if env.get("simulate"):
        return simulate_return_law(model.mdp, policy, np.array(b), env["simulate"], rng)
    return exact_return_law(model.mdp, policy, np.array(b))


def _progress(model: NeuralArbiter, queries: list[Query], env: Config) -> dict[str, float]:
    """Gain-only behaviour on evenly spaced training specifications.

    Draws nothing from the training stream, so recording does not change training.
    """
    index = np.linspace(0, len(queries) - 1, min(PROGRESS_SPECS, len(queries))).astype(int)
    gain, rows = model.gain, []
    rng = stream_rng("val", 0, 3)
    for i in index:
        query = queries[i]
        law = return_law(env, model, model.batch_policy(gain, query), query.b, rng)
        risk = true_risk(law, query)
        error = abs(model.initial_risk(gain, query) - risk)
        rows.append((error, max(risk - query.delta, 0.0), float(law[1] @ (law[0] @ gain))))
    names = ("risk_error", "excess", "return_gain")
    return dict(zip(names, np.mean(rows, axis=0).tolist(), strict=True))


def find_run(cfg: Config, results: Path) -> Path | None:
    """The newest run folder with this environment, method and seed, if any."""
    pattern = f"{cfg['env']['name']}_{cfg['method']}_s{cfg['seed']}_*"
    found = sorted(Path(results).glob(pattern))
    if not found:
        return None
    if yaml.safe_load((found[-1] / "config.yaml").read_text()) != cfg:
        raise ValueError(f"{found[-1]} was run with other settings; move it away first")
    return found[-1]


def train(cfg: Config, splits: Path, results: Path, *, resume: Path | None = None) -> Path:
    """Train on the training split and record the M3 risk-error check. Returns the run folder."""
    if resume is not None:
        run = Path(resume)
        if yaml.safe_load((run / "config.yaml").read_text()) != cfg:
            raise ValueError(f"{run} was started with other settings")
    else:
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        run = Path(results) / f"{cfg['env']['name']}_{cfg['method']}_s{cfg['seed']}_{stamp}"
        run.mkdir(parents=True)
        (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        (run / "env.txt").write_text(_environment_report())

    model = build_model(cfg, splits)
    checkpoint, done, before = run / "checkpoint.pt", 0, 0.0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_training_state(saved["model"])
        done, before = saved["done"], saved["seconds"]
    _snapshot(run, f"source_from_{done}.tar.gz" if done else "source.tar.gz")
    queries = training_queries(splits, cfg["env"])
    history, window = [], []
    if done and (run / "history.parquet").exists():
        kept = pd.read_parquet(run / "history.parquet").query("iteration <= @done")
        history = kept.to_dict("records")
    (run / "snapshots").mkdir(exist_ok=True)

    def record(iteration: int) -> None:
        losses = pd.DataFrame(window).mean().to_dict()
        history.append({"iteration": iteration} | losses | _progress(model, queries, cfg["env"]))
        window.clear()
        pd.DataFrame(history).to_parquet(run / "history.parquet")

    def snapshot(iteration: int) -> None:
        torch.save(model.state(), run / "snapshots" / f"{iteration:06d}.pt")

    start = time.time()

    def at_checkpoint(n: int) -> None:
        record(n)
        if n % (2 * cfg["checkpoint_every"]) == 0:
            snapshot(n)
        save_checkpoint(checkpoint, model, n, before + time.time() - start)

    model.train(
        cfg["iterations"],
        start=done,
        every=cfg["checkpoint_every"],
        checkpoint=at_checkpoint,
        observe=lambda stats: window.append(dict(stats)),
    )
    seconds = before + time.time() - start
    torch.save(model.state(), run / "model.pt")
    if window:
        record(cfg["iterations"])
        snapshot(cfg["iterations"])

    rng = stream_rng("val", cfg["seed"])
    count = cfg["gate_specs"] or len(queries)
    picked = rng.choice(len(queries), min(count, len(queries)), replace=False)
    omegas = draw_preferences(rng, len(picked), model.gain, model.config.gain_fraction)
    rows = []
    for i, omega in zip(picked, omegas, strict=True):
        query = queries[i]
        law = return_law(cfg["env"], model, model.batch_policy(omega, query), query.b, rng)
        exact, estimate = true_risk(law, query), model.initial_risk(omega, query)
        rows.append(
            {
                "spec": int(i),
                "delta": query.delta,
                "gain_only": bool(np.array_equal(omega, model.gain)),
                "risk_estimate": estimate,
                "risk_exact": exact,
                "risk_error": abs(estimate - exact),
                "return_gain": float(law[1] @ (law[0] @ model.gain)),
                "train_seconds": seconds,
                "peak_memory_mb": _peak_memory_mb(),
            }
        )
    pd.DataFrame(rows).to_parquet(run / "metrics.parquet")
    checkpoint.unlink(missing_ok=True)
    return run


def load_run(run: Path, splits: Path) -> tuple[Config, NeuralArbiter]:
    cfg = yaml.safe_load((Path(run) / "config.yaml").read_text())
    model = build_model(cfg, splits)
    model.load_state(torch.load(Path(run) / "model.pt", map_location=model.config.device))
    return cfg, model


# ----- certification library -----


def _library_policies(
    run: Path,
    model: NeuralArbiter,
    queries: list[Query],
    omegas: np.ndarray,
    index: np.ndarray,
    snapshot: np.ndarray | None = None,
) -> list[tuple[BatchPolicy, np.ndarray]]:
    """Frozen greedy policies, each fixing one training specification.

    `snapshot` names, per policy, the saved iteration its weights come from; without it
    every policy uses the model's own weights.
    """
    policies = [
        (model.batch_policy(om, queries[i], greedy=True), np.array(queries[i].b))
        for om, i in zip(omegas, index, strict=True)
    ]
    if snapshot is None:
        return policies
    device = model.config.device
    weights = {
        n: torch.load(Path(run) / "snapshots" / f"{n:06d}.pt", map_location=device)
        for n in set(snapshot.tolist())
    }

    def frozen(policy: BatchPolicy, state: dict) -> BatchPolicy:
        def call(t: int, states: np.ndarray, slack: np.ndarray) -> np.ndarray:
            model.load_state(state)
            return policy(t, states, slack)

        return call

    return [
        (frozen(pi, weights[n]), b) for (pi, b), n in zip(policies, snapshot.tolist(), strict=True)
    ]


def build_library(
    run: Path,
    splits: Path,
    *,
    episodes: int,
    order: int | None,
    zeta: float,
    snapshots: bool = False,
) -> None:
    """`order` defaults to the largest subset of the run's basis (3 for the query critic).

    With `snapshots`, the same specifications are spread evenly, in order, over the run's
    saved weights and written to library_snapshots.npz.
    """
    cfg, model = load_run(run, splits)
    if order is None:
        order = max(len(S) for S in model.basis) or 3
    queries = training_queries(splits, cfg["env"])
    rng = stream_rng("train", cfg["seed"], 1)  # the choice of policies, not their episodes
    index = rng.choice(
        len(queries), cfg["library_size"], replace=cfg["library_size"] > len(queries)
    )
    omegas = draw_preferences(rng, len(index), model.gain, model.config.gain_fraction)
    extra = {}
    if snapshots:
        saved = sorted(int(p.stem) for p in (Path(run) / "snapshots").glob("*.pt"))
        if not saved:
            raise ValueError(f"{run} has no snapshots")
        extra["snapshot"] = np.array(saved)[np.arange(len(index)) * len(saved) // len(index)]
    policies = _library_policies(run, model, queries, omegas, index, extra.get("snapshot"))
    returns = sample_library(model.mdp, policies, episodes, seed=cfg["seed"])
    np.savez_compressed(
        Path(run) / ("library_snapshots.npz" if snapshots else "library.npz"),
        returns=np.stack(returns),
        omegas=omegas,
        index=index,
        order=order,
        zeta=zeta,
        **extra,
    )


# ----- evaluation -----


def evaluate(run: Path, splits: Path, *, phase: str, snapshots: bool = False) -> pd.DataFrame:
    """Certified and direct mode on one split, with exact ground truth.

    With `snapshots`, certified mode only, on the snapshot library, never on test.
    """
    if phase not in EVAL_PHASES:
        raise ValueError(f"evaluation phase must be one of {EVAL_PHASES}")
    if snapshots and phase == "test":
        raise ValueError("the snapshot library is for validation and probe only")
    suffix = "_snapshots" if snapshots else ""
    output = Path(run) / f"eval_{phase}{suffix}.parquet"
    if phase == "test" and output.exists():
        raise ValueError("this run has already been evaluated on the test split")
    cfg, model = load_run(run, splits)
    env, n = cfg["env"], cfg["env"]["n_tasks"]
    entries = split_queries(splits, phase, "test" if phase == "test" else "val", env)

    library = np.load(Path(run) / f"library{suffix}.npz")
    returns, order, zeta = list(library["returns"]), int(library["order"]), float(library["zeta"])
    policies = _library_policies(
        run,
        model,
        training_queries(splits, env),
        library["omegas"],
        library["index"],
        library["snapshot"] if snapshots else None,
    )
    laws = [exact_return_law(model.mdp, pi, b) for pi, b in policies]

    bank, utility = bank_from_returns(returns, [env["grid"]] * n, order)
    if cfg["kind"] == "arbiter_anchored":  # certify with the moments of the run's own basis
        kept = {S: m for S, m in bank.moments.items() if S in set(model.basis)}
        bank = dataclasses.replace(bank, moments=kept)
    eta = hoeffding_radius(
        d=n,
        order=order,
        grid_size=len(env["grid"]),
        n_policies=len(returns),
        zeta=zeta,
        n_episodes=len(returns[0]),
    )
    store = ReturnBank(returns)
    count = monotone_query_count(n, len(env["grid"]))
    gain = model.gain

    rows = []
    for k, queries in enumerate(entries):
        common = {"query": k, "n_queries": len(queries), "delta": max(q.delta for q in queries)}
        events = [Query(q.F, q.b[:n], q.delta) for q in queries]
        rounded = [Query(q.F, round_up(q.b, env["grid"], n), q.delta) for q in queries]
        decisions = {
            cfg["method"]: certify_queries(bank, eta, events, utility(gain)),
            "return_bank": store.certify(
                rounded, store.utilities(gain), n_queries=count, zeta=zeta
            ),
        }
        for method, decision in decisions.items():
            excess = 0.0
            if not decision.refused:
                excess = max(
                    decision.weights @ np.array([true_risk(law, q) for law in laws]) - q.delta
                    for q in queries
                )
            rows.append(
                common
                | {
                    "method": method,
                    "mode": "certified",
                    "refused": decision.refused,
                    "value": np.nan if decision.refused else decision.value,
                    "violated": bool(excess > 1e-9),
                    "excess": max(float(excess), 0.0),
                }
            )
        if snapshots or len(queries) != 1:
            continue  # the actor is conditioned on a single query
        query = queries[0]
        for greedy in (False, True):
            policy = model.batch_policy(gain, query, greedy=greedy)
            law = exact_return_law(model.mdp, policy, np.array(query.b))
            risk = true_risk(law, query)
            estimate = np.nan
            if not greedy:  # the critic estimate refers to the sampled actor
                estimate = model.initial_risk(gain, query)
            rows.append(
                common
                | {
                    "method": cfg["method"],
                    "mode": "direct",
                    "greedy": greedy,
                    "refused": False,
                    "value": float(law[1] @ (law[0] @ gain)),
                    "violated": bool(risk > query.delta + 1e-9),
                    "excess": max(risk - query.delta, 0.0),
                    "risk_exact": risk,
                    "risk_estimate": estimate,
                }
            )
    table = pd.DataFrame(rows)
    table.to_parquet(output)
    return table
