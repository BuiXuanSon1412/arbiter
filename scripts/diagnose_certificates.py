"""M3 task A: the same margin types for ARBITER and the return bank, on the same episodes.

python scripts/diagnose_certificates.py --seed 0

Reads the saved ARBITER libraries and the validation and probe splits, never the test split.
Writes results/m3_diagnosis/certificates_s<seed>.parquet, one row per (phase, query, method,
margin). Aggregated by scripts/m3_report.py.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from arbiter.eval import runs
from arbiter.eval.optimum import min_failure_probability
from arbiter.eval.rollout import exact_return_law
from arbiter.logic.formula import cube_points
from arbiter.logic.mobius import mobius
from arbiter.logic.splits import _monotone_tables
from arbiter.risk import margins
from arbiter.risk.certificate import select_mixture
from arbiter.risk.features import TIE_TOL
from arbiter.risk.interval_lp import interval

ROOT = Path(__file__).parents[1]
OUT = ROOT / "results" / "m3_diagnosis"
N_TASKS, ZETA, REPS = 5, 0.05, 1000
CUBE = cube_points(N_TASKS)


def moment_sets(order):
    masks = [m for m in range(1, 2**N_TASKS) if bin(m).count("1") <= order]
    sets = [frozenset(i for i in range(N_TASKS) if m >> i & 1) for m in masks]
    tables = np.array([[(x & m) == m for x in range(2**N_TASKS)] for m in masks], float)
    return sets, tables


def patterns_of(Z, axes):
    """Failure pattern of every outcome in Z (A, n) at every grid threshold vector: (T, A)."""
    grids = np.meshgrid(*axes, indexing="ij")
    thresholds = np.stack([g.ravel() for g in grids], axis=1)  # (T, n), last task fastest
    fails = Z[None, :, :N_TASKS] <= thresholds[:, None, :] + TIE_TOL
    return thresholds, fails @ (1 << np.arange(N_TASKS))


def frequencies(patterns, weights):
    """Weight of each failure pattern at each threshold vector: (T, 2^n)."""
    return np.stack([np.bincount(row, weights=weights, minlength=2**N_TASKS) for row in patterns])


def lp_upper(F, sets, lower, upper):
    """Upper end of the interval LP for moments boxed in [lower, upper]."""
    basis = [frozenset(), *sets]
    center = dict(zip(sets, (lower + upper) / 2, strict=True))
    radius = dict(zip(sets, np.maximum((upper - lower) / 2, 1e-9), strict=True))
    center[frozenset()], radius[frozenset()] = 1.0, 0.0
    return interval(F, basis, center, radius, N_TASKS).U


def main(seed: int) -> None:
    (run,) = sorted((ROOT / "results").glob(f"corr_mdp_arbiter_anchored_s{seed}_*"))
    cfg, model = runs.load_run(run, ROOT / "splits")
    env = cfg["env"]
    library = np.load(run / "library.npz")
    returns = library["returns"]  # (M, N, 6)
    M, N = returns.shape[:2]
    gain = np.eye(returns.shape[2])[N_TASKS:].mean(0)
    utility = returns.mean(axis=1) @ gain

    axes = [np.asarray(env["grid"], float)] * N_TASKS
    rules = np.array([t for t in _monotone_tables(N_TASKS) if 0 < t.sum() < 2**N_TASKS], float)
    n_thresholds = len(env["grid"]) ** N_TASKS
    class_size = len(rules) * n_thresholds  # C: every monotone rule at every grid vector
    sets3, phi3 = moment_sets(3)
    sets5, phi5 = moment_sets(5)
    bases = {"arbiter_b3": (sets3, phi3), "arbiter_full": (sets5, phi5)}
    gammas = {
        name: sum(len(env["grid"]) ** len(S) for S in sets) for name, (sets, _) in bases.items()
    }

    queries = []
    for phase in ("val", "probe"):
        for k, (q,) in enumerate(runs.split_queries(ROOT / "splits", phase, "val", env)):
            b = runs.round_up(q.b, env["grid"], N_TASKS)[:N_TASKS]
            index = [env["grid"].index(x) for x in b]
            t = int(np.ravel_multi_index(index, [len(env["grid"])] * N_TASKS))
            table = q.F.evaluate(CUBE).astype(float)
            order = max(len(S) for S in mobius(q.F, N_TASKS))
            queries.append((phase, k, q, t, table, order))

    # Ground truth: exact pattern probabilities of every library policy.
    train = runs.training_queries(ROOT / "splits", env)
    policies = runs._library_policies(model, train, library["omegas"], library["index"])
    truth, sample = [], []  # (T, 32) per policy
    atoms = []
    for j, (pi, b) in enumerate(policies):
        Z, p = exact_return_law(model.mdp, pi, b)
        thresholds, pat = patterns_of(Z, axes)
        truth.append(frequencies(pat, p))
        Za, counts = np.unique(returns[j], axis=0, return_counts=True)
        _, pat = patterns_of(Za, axes)
        atoms.append((counts, pat))
        sample.append(frequencies(pat, counts.astype(float)))
    truth, sample = np.stack(truth), np.stack(sample)  # (M, T, 32)

    any_policy = min_failure_probability(
        model.mdp,
        np.stack([table for *_, table, _ in queries]),
        np.stack([thresholds[t] for _, _, _, t, _, _ in queries]),
    )

    # Bootstrap constants: the max over policies, per replicate, then the 1 - zeta quantile.
    classes = {"all": rules, "moments_b3": phi3, "moments_full": phi5}
    maxima = {name: np.zeros((2, REPS)) for name in [*classes, "val"]}
    for j, (counts, pat) in enumerate(atoms):
        for name, tables in classes.items():
            rng = np.random.default_rng([seed, j, 7])
            got = margins.bootstrap_maxima(counts, pat, tables, reps=REPS, rng=rng)
            maxima[name] = np.maximum(maxima[name], got)
        for phase, _, _, t, table, _ in queries:
            if phase == "val":
                rng = np.random.default_rng([seed, j, 7])  # same draws for every query
                got = margins.bootstrap_maxima(
                    counts, pat[t : t + 1], table[None], reps=REPS, rng=rng
                )
                maxima["val"] = np.maximum(maxima["val"], got)
        print(f"seed {seed}: bootstrap policy {j + 1}/{M}", flush=True)
    constants = {name: np.quantile(v, 1 - ZETA, axis=1) for name, v in maxima.items()}

    rows = []
    for number, (phase, k, q, t, table, order) in enumerate(queries):
        k_rule = sample[:, t, :] @ table  # (M,)
        p_hat = k_rule / N
        p_true = truth[:, t, :] @ table
        k_moment = {name: sample[:, t, :] @ phi.T for name, (_, phi) in bases.items()}
        U: dict[tuple[str, str], np.ndarray] = {}

        def solve(name, lower, upper, F=q.F):
            sets = bases[name][0]
            return np.array([lp_upper(F, sets, lower[j], upper[j]) for j in range(M)])

        U["bank", "floor"] = p_hat
        for name in bases:
            m = k_moment[name] / N
            U[name, "floor"] = solve(name, m, m)
        for family, bound in margins.BOUNDS.items():
            U["bank", family] = bound(k_rule, N, ZETA / (M * class_size))[1]
            for name in bases:
                U[name, family] = solve(name, *bound(k_moment[name], N, ZETA / (M * gammas[name])))
            # Single-variable margin: a decodable rule is one sample mean of F(e).
            U["bank", f"single_{family}"] = U["bank", family]
            U["arbiter_full", f"single_{family}"] = U["bank", family]
            if order <= 3:
                U["arbiter_b3", f"single_{family}"] = U["bank", family]
            else:  # falls back to the LP; the union covers both kinds of event
                delta = ZETA / (M * (class_size + gammas["arbiter_b3"]))
                U["arbiter_b3", f"single_{family}"] = solve(
                    "arbiter_b3", *bound(k_moment["arbiter_b3"], N, delta)
                )

        for scale, label in enumerate(("", "_studentized")):

            def margin(k, name, scale=scale):
                c = constants[name][scale]
                return c * margins.smoothed_sd(k, N) if scale else np.full(np.shape(k), c)

            for cls in ("all", "val"):
                key = f"boot_{cls}{label}_calibrated"
                U["bank", key] = np.minimum(p_hat + margin(k_rule, cls), 1)
                U["arbiter_full", key] = U["bank", key]
                if order <= 3:
                    U["arbiter_b3", key] = U["bank", key]
                elif cls == "all":  # moments are monotone rules, so the constant covers them
                    k_m = k_moment["arbiter_b3"]
                    r = margin(k_m, cls)
                    U["arbiter_b3", key] = solve(
                        "arbiter_b3",
                        np.clip(k_m / N - r, 0, 1),
                        np.clip(k_m / N + r, 0, 1),
                    )
            for name in bases:
                k_m = k_moment[name]
                r = margin(k_m, f"moments_{name.split('_')[1]}")
                U[name, f"boot_moments{label}_calibrated"] = solve(
                    name, np.clip(k_m / N - r, 0, 1), np.clip(k_m / N + r, 0, 1)
                )

        feasible_library = bool(p_true.min() <= q.delta + 1e-9)
        feasible_any = bool(any_policy[number] <= q.delta + 1e-9)
        for (method, margin_name), bounds in U.items():
            reference = "boot_all" + ("_studentized" if "studentized" in margin_name else "")
            reference += "_calibrated"
            bank_key = reference if margin_name.startswith("boot_moments") else margin_name
            decision = select_mixture(bounds[None], np.array([q.delta]), utility)
            risk = np.nan if decision.refused else float(decision.weights @ p_true)
            rows.append(
                {
                    "run": run.name,
                    "seed": seed,
                    "phase": phase,
                    "query": k,
                    "order": order,
                    "delta": q.delta,
                    "method": method,
                    "margin": margin_name,
                    "mean_margin": float(np.mean(bounds - p_hat)),
                    "tighter_than_bank": float(np.mean(bounds < U["bank", bank_key] - 1e-9)),
                    "bound_misses": float(np.mean(bounds < p_true - 1e-12)),
                    "infeasible_lp": float(np.mean(np.isnan(bounds))),
                    "refused": bool(decision.refused),
                    "value": np.nan if decision.refused else decision.value,
                    "risk": risk,
                    "violated": bool(not decision.refused and risk > q.delta + 1e-9),
                    "feasible_library": feasible_library,
                    "feasible_any": feasible_any,
                    "min_risk_any": float(any_policy[number]),
                    "min_risk_library": float(p_true.min()),
                }
            )
        if number % 20 == 0:
            print(f"seed {seed}: query {number + 1}/{len(queries)}", flush=True)

    pd.DataFrame(rows).to_parquet(OUT / f"certificates_s{seed}.parquet")
    pd.DataFrame(
        [
            {"seed": seed, "class": n, "plain": c[0], "studentized": c[1]}
            for n, c in constants.items()
        ]
    ).assign(
        rules=len(rules),
        thresholds=n_thresholds,
        class_size=class_size,
        policies=M,
        episodes=N,
        moments_b3=gammas["arbiter_b3"],
        moments_full=gammas["arbiter_full"],
    ).to_csv(OUT / f"constants_s{seed}.csv", index=False)
    print(f"seed {seed}: done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    main(parser.parse_args().seed)
