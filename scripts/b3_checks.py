"""M3 task B3: evidence on why the moment critic's rule risk is less accurate. No training.

python scripts/b3_checks.py collect --run results/<run_id> [--specs 40]
python scripts/b3_checks.py report

`collect` evaluates a finished ARBITER run (frozen networks) on the states its own policy
reaches, for the first `--specs` training specifications of the gate check, and writes
weighted sums to results/m3_diagnosis/b3/stats_<tag>.json. `report` turns the stats and the
Bellman-residual files of B1 and B2 into results/m3_diagnosis/b3_tables.md.

Four questions (HANDOFF "B3"):
1. Does the error grow with the horizon as sum_t xi_t (Theorem 9)?  residual files
2. Is the slack input badly scaled near the failure boundary?       slack bins
3. Do moments weigh into the rule in line with their loss weight?   decoding sums
4. Does one head for all moments hurt the higher orders?            consistency sums
"""

import argparse
import json
from pathlib import Path

import diagnose_critic as dc
import m3_report
import numpy as np
import pandas as pd
import torch
import yaml

from arbiter.algo.preferences import draw_preferences
from arbiter.eval import runs
from arbiter.eval.rollout import stream_rng
from arbiter.logic.mobius import mobius

ROOT = Path(__file__).parents[1]
OUT = ROOT / "results" / "m3_diagnosis"
B3 = OUT / "b3"
SLACK_EDGES = [0.0, 0.05, 0.25, 0.5, 1.0, 2.0, np.inf]


def heads(model, omega, query, layer, t):
    """Critic output per ensemble head and action: (heads, states, actions, moments)."""
    n = len(layer["states"])
    with torch.no_grad():
        x = model._features(
            layer["states"],
            layer["slack"],
            np.full(n, t),
            np.tile(omega, (n, 1)),
            model.encoder(query.F, model._tensor(layer["slack"])),
            np.full(n, query.delta),
        )
        return torch.sigmoid(model.moments(x)).cpu().numpy().astype(float)


class Sums:
    """Weighted sums, added across specifications and steps."""

    def __init__(self) -> None:
        self.v: dict[str, float] = {}

    def add(self, key: str, value) -> None:
        self.v[key] = self.v.get(key, 0.0) + float(value)


def collect(run: Path, count: int) -> None:
    cfg, model = runs.load_run(run, ROOT / "splits")
    sets, d = model.basis, model.d
    sizes = np.array([len(S) for S in sets])
    member = dc.members(sets, d)
    queries = runs.training_queries(ROOT / "splits", cfg["env"])
    rng = stream_rng("val", cfg["seed"])  # the draws of the gate check
    picked = rng.choice(len(queries), len(queries), replace=False)
    omegas = draw_preferences(rng, len(picked), model.gain, model.config.gain_fraction)
    index = {S: i for i, S in enumerate(sets)}
    sums = Sums()
    for number in range(min(count, len(picked))):
        query, omega = queries[picked[number]], omegas[number]
        layers = dc.reachable(model.mdp, model.batch_policy(omega, query), np.array(query.b, float))

        def terminal(slack, F=query.F):
            return dc.terminal_values(F, member, slack)

        exact, _ = dc.backward(layers, terminal, model.n_actions)
        coefficients = mobius(query.F, d)
        alpha = np.array([coefficients.get(S, 0) for S in sets], float)
        variables = sorted(query.F.variables())
        for t, L in enumerate(layers):
            w = L["mass"] / L["mass"].sum()
            per_head = heads(model, omega, query, L, t)  # (H, n, A, M)
            by_head = np.einsum("sa,hsam->hsm", L["probs"], per_head)
            est = by_head.mean(0)
            truth = exact[t][:, : len(sets)]
            eps = est - truth
            rule_truth = exact[t][:, -1]
            rule_eps = np.clip(est @ alpha, 0, 1) - rule_truth
            total = w.sum()
            sums.add("weight", total)
            sums.add("rule_abs", w @ np.abs(rule_eps))
            sums.add("rule_sq", w @ rule_eps**2)

            # (2) slack input: error by distance of the task slacks to the failure boundary.
            slack = L["slack"][:, variables]
            nearest = np.abs(slack).min(1)
            where = np.searchsorted(SLACK_EDGES, nearest, side="right") - 1
            for b in np.unique(where):
                at = where == b
                sums.add(f"slack{b}.weight", w[at].sum())
                sums.add(f"slack{b}.rule_abs", w[at] @ np.abs(rule_eps[at]))
                sums.add(f"slack{b}.rule_signed", w[at] @ rule_eps[at])
                one = eps[:, sizes == 1]
                sums.add(f"slack{b}.m1_abs", w[at] @ np.abs(one[at]).mean(1))
            values, ww = slack.ravel(), np.repeat(w, slack.shape[1])
            sums.add(f"t{t}.c_w", ww.sum())
            sums.add(f"t{t}.c_sum", ww @ values)
            sums.add(f"t{t}.c_sq", ww @ values**2)
            sums.add(f"t{t}.c_neg", ww[values < 0].sum())
            sums.add(f"t{t}.c_near", ww[np.abs(values) < 0.05].sum())
            for key, fun in (("c_min", np.min), ("c_max", np.max)):
                old = sums.v.get(f"t{t}.{key}")
                new = float(fun(values))
                sums.v[f"t{t}.{key}"] = new if old is None else float(fun([old, new]))

            # (3) how the moment errors add up in the rule.
            contribution = {
                k: eps[:, sizes == k] @ alpha[sizes == k] for k in (1, 2, 3) if (sizes == k).any()
            }
            sums.add("alpha_l1", total * np.abs(alpha).sum())
            sums.add("worst_case", w @ (np.abs(eps) @ np.abs(alpha)))
            sums.add("signed_sum_abs", w @ np.abs(sum(contribution.values())))
            sums.add("rss_sizes", w @ np.sqrt(sum(c**2 for c in contribution.values())))
            for k, c in contribution.items():
                sums.add(f"contrib{k}.abs", w @ np.abs(c))
                sums.add(f"contrib{k}.sq", w @ c**2)
                sums.add(f"contrib{k}.x_rule", w @ (c * (est @ alpha - rule_truth)))
                sums.add(f"size{k}.eps_abs", w @ np.abs(eps[:, sizes == k]).mean(1))
                cols = np.flatnonzero(sizes == k)
                used = alpha[cols] != 0  # moments this rule actually decodes with
                sums.add(f"size{k}.n_cols", total * len(cols))
                sums.add(f"size{k}.n_used", total * used.sum())
                if used.any():
                    sums.add(f"size{k}.used_eps", w @ np.abs(eps[:, cols[used]]).sum(1))
                if not used.all():
                    sums.add(f"size{k}.unused_eps", w @ np.abs(eps[:, cols[~used]]).sum(1))
                sums.add(f"size{k}.alpha_abs", total * np.abs(alpha[sizes == k]).mean())
                for j, c2 in contribution.items():
                    if j < k:
                        sums.add(f"contrib{j}x{k}", w @ (c * c2))

            # (4) consistency of the moments with each other, and spread between heads.
            for k in (2, 3):
                cols = np.flatnonzero(sizes == k)
                over, excess = 0.0, 0.0
                for col in cols:
                    S = sets[col]
                    lower = np.min([est[:, index[S - {i}]] for i in S], axis=0)
                    gap = est[:, col] - lower
                    over += w[gap > 1e-3].sum() / len(cols)
                    excess += w @ np.maximum(gap, 0) / len(cols)
                    t_gap = truth[:, col] - np.min([truth[:, index[S - {i}]] for i in S], axis=0)
                    assert t_gap.max() < 1e-9, "exact moments must be nested"
                sums.add(f"nest{k}.share", over)
                sums.add(f"nest{k}.excess", excess)
            for k in (1, 2, 3):
                cols = sizes == k
                spread = np.abs(by_head[0][:, cols] - by_head[1][:, cols]).mean(1)
                sums.add(f"size{k}.spread", w @ spread)
        print(f"{run.name}: {number + 1}/{count}", flush=True)
    B3.mkdir(parents=True, exist_ok=True)
    tag = f"{cfg['method']}_s{cfg['seed']}"
    payload = {"run": run.name, "specs": count, "sums": sums.v}
    (B3 / f"stats_{tag}.json").write_text(json.dumps(payload))


def ratio(s, a, b):
    return s[a] / s[b] if s.get(b) else float("nan")


def report() -> None:
    lines = [
        "# M3 task B3: checks on the moment critic\n",
        "Generated by `scripts/b3_checks.py report`; do not edit. Training queries only; the "
        "frozen networks are evaluated, nothing is trained.\n",
    ]
    horizon(lines)
    stats = [json.loads(p.read_text()) for p in sorted(B3.glob("stats_*.json"))]
    if stats:
        slack_tables(lines, stats)
        input_scales(lines, stats)
        decoding_tables(lines, stats)
        consistency_tables(lines, stats)
    (OUT / "b3_tables.md").write_text("\n".join(lines), encoding="utf-8")
    print(OUT / "b3_tables.md")


def residual_sets():
    sets = {
        "original runs (5 seeds, own policies)": sorted(OUT.glob("residuals_arbiter_*.parquet"))
    }
    shared = sorted((OUT / "b2").glob("residuals_arbiter_anchored_s*.parquet"))
    if shared:
        sets["B2 critics (shared frozen policy, shared data)"] = shared
    return sets


def horizon(out) -> None:
    out.append("## 1. Does the error grow like sum_t xi_t (Theorem 9)?\n")
    out.append(
        "`xi` is the one-step Bellman residual of the critic at step t, the sup over visited "
        "states and all actions. `bound` at step t is the sum of xi from t to T-1, which "
        "Theorem 9 gives for the sup error D_t of an anchored critic. `observed sup` is D_t "
        "measured against the exact moments; `observed mean` is the same, weighted by visit "
        "probability. Moments with |S| >= 1, means over specifications, moments and seeds.\n"
    )
    for title, paths in residual_sets().items():
        raw = pd.concat([pd.read_parquet(p) for p in paths])
        raw = raw[raw["size"] > 0].copy()
        horizon_steps = raw.t.max() + 1
        raw = raw.sort_values(["seed", "spec", "output", "t"])
        raw["bound"] = raw.iloc[::-1].groupby(["seed", "spec", "output"]).xi.cumsum().iloc[::-1]
        raw["steps_to_go"] = horizon_steps - raw.t
        broken = (raw.sup_error > raw.bound + 1e-9).mean()
        rows = []
        for steps, g in raw.groupby("steps_to_go"):
            by_seed = g.groupby("seed")
            rows.append(
                [
                    steps,
                    m3_report.ci(by_seed.xi.mean(), 4),
                    m3_report.ci(by_seed.bound.mean(), 4),
                    m3_report.ci(by_seed.sup_error.mean(), 4),
                    m3_report.ci(by_seed.mean_error.mean(), 4),
                    f"{g.sup_error.sum() / g.bound.sum():.3f}",
                ]
            )
        header = ["steps to go", "xi_t", "bound", "observed sup", "observed mean", "sup / bound"]
        out.append(f"### {title}\n")
        out.append(m3_report.markdown(header, rows))
        out.append(
            f"Share of (specification, moment, step) cases where observed sup > bound: "
            f"{broken:.4f} (the theorem says 0).\n"
        )
        first = raw[raw.t == 0]
        rho = []
        for size, g in first.groupby("size"):
            rho.append(
                [
                    size,
                    f"{g.bound.corr(g.sup_error, method='spearman'):.2f}",
                    f"{g.bound.corr(g.mean_error, method='spearman'):.2f}",
                ]
            )
        out.append(
            "Rank correlation across (seed, specification, moment) at step 0, between the "
            "bound and the observed error:\n"
        )
        out.append(m3_report.markdown(["|S|", "bound vs sup", "bound vs mean"], rho))
        # Does error grow by roughly one xi per extra step?
        mean = raw.groupby("steps_to_go").mean_error.mean().sort_index()
        xi = raw.groupby("steps_to_go").xi.mean().sort_index()
        rows = [
            [s, f"{mean[s]:.4f}", f"{mean[s] - mean.get(s - 1, 0):.4f}", f"{xi[s]:.4f}"]
            for s in mean.index
        ]
        out.append(
            "Growth of the observed mean error per extra step to go, against that step's xi:\n"
        )
        out.append(
            m3_report.markdown(
                ["steps to go", "observed mean", "increase over one fewer step", "xi at that step"],
                rows,
            )
        )


def merged(stats):
    total: dict[str, float] = {}
    for s in stats:
        for k, v in s["sums"].items():
            if k.endswith(("c_min", "c_max")):
                continue
            total[k] = total.get(k, 0.0) + v
    return total


def slack_tables(out, stats) -> None:
    n = len(stats)
    out.append("## 2. Budget input (slack) scale and error near the failure boundary\n")
    out.append(
        f"{n} ARBITER runs, {stats[0]['specs']} specifications each (first of the gate check). "
        "The networks receive the raw slack c = b - (discounted reward so far), with the "
        "failure event decided by its sign at the end. Distance is the smallest |c| over the "
        "tasks the rule uses.\n"
    )
    total = merged(stats)
    rows = []
    for b in range(len(SLACK_EDGES) - 1):
        if total.get(f"slack{b}.weight", 0) == 0:
            continue
        label = f"[{SLACK_EDGES[b]:g}, {SLACK_EDGES[b + 1]:g})"
        w = total[f"slack{b}.weight"]
        rows.append(
            [
                label,
                f"{w / total['weight']:.3f}",
                f"{total[f'slack{b}.rule_abs'] / w:.4f}",
                f"{total[f'slack{b}.rule_signed'] / w:.4f}",
                f"{total[f'slack{b}.m1_abs'] / w:.4f}",
            ]
        )
    out.append(
        m3_report.markdown(
            [
                "distance to boundary",
                "share of weight",
                "rule MAE",
                "rule signed error",
                "|S| = 1 moment MAE",
            ],
            rows,
        )
    )
    rows = []
    for t in range(8):
        if f"t{t}.c_w" not in total:
            break
        w = total[f"t{t}.c_w"]
        mean = total[f"t{t}.c_sum"] / w
        std = (total[f"t{t}.c_sq"] / w - mean**2) ** 0.5
        low = min(s["sums"][f"t{t}.c_min"] for s in stats)
        high = max(s["sums"][f"t{t}.c_max"] for s in stats)
        rows.append(
            [
                t,
                f"{low:.2f}",
                f"{high:.2f}",
                f"{mean:.2f}",
                f"{std:.2f}",
                f"{total[f't{t}.c_neg'] / w:.3f}",
                f"{total[f't{t}.c_near'] / w:.3f}",
            ]
        )
    out.append(
        "Range of the slack values the network is fed, by step (task coordinates the "
        "rule uses, visit-weighted):\n"
    )
    out.append(
        m3_report.markdown(
            ["t", "min", "max", "mean", "std", "share below 0", "share within 0.05 of 0"], rows
        )
    )


def input_scales(out, stats) -> None:
    """Range of every network input, from the training split and the environment."""
    cfg = yaml.safe_load(
        next((ROOT / "results").glob("corr_mdp_arbiter_*_s0_*/config.yaml")).read_text()
    )
    env = cfg["env"]
    queries = runs.training_queries(ROOT / "splits", env)
    deltas = sorted({q.delta for q in queries})
    low = min(v for st in stats for k, v in st["sums"].items() if k.endswith("c_min"))
    high = max(v for st in stats for k, v in st["sums"].items() if k.endswith("c_max"))
    out.append("Range of every input of the critic (training split and environment):\n")
    out.append(
        m3_report.markdown(
            ["input", "values", "range"],
            [
                ["state", "one-hot, 2 states", "0 or 1"],
                [
                    "slack c (tasks the rules use)",
                    f"b in {env['thresholds']} minus reward so far",
                    f"{low:g} to {high:g}",
                ],
                [
                    "t / T",
                    f"T = {env['horizon']}",
                    f"0 to {(env['horizon'] - 1) / env['horizon']:g}",
                ],
                ["preference omega", "gain-only or Dirichlet(1)", "each in [0, 1], sums to 1"],
                [
                    "limit delta",
                    f"{len(deltas)} training values",
                    f"{min(deltas):g} to {max(deltas):g}",
                ],
            ],
        )
    )


def decoding_tables(out, stats) -> None:
    total, w = merged(stats), merged(stats)["weight"]
    out.append("## 3. Loss weighting across moments and how errors add up in the rule\n")
    out.append(
        "The critic loss averages the cross-entropy over all outputs, so every moment has the "
        "same weight, whatever its coefficient alpha_S in the rule. The rule error is "
        "sum_S alpha_S * (moment error). 'Contribution of |S| = k' is that sum restricted to "
        "subsets of size k. Visit-weighted over all steps and specifications.\n"
    )
    squares = sum(total.get(f"contrib{j}.sq", 0) for j in (1, 2, 3))
    rows = []
    for k in (1, 2, 3):
        if f"contrib{k}.abs" not in total:
            continue
        used, unused = total[f"size{k}.n_used"], total[f"size{k}.n_cols"] - total[f"size{k}.n_used"]
        rows.append(
            [
                k,
                f"{total[f'size{k}.eps_abs'] / w:.4f}",
                f"{total[f'size{k}.used_eps'] / used:.4f}" if used else "-",
                f"{total[f'size{k}.unused_eps'] / unused:.4f}" if unused else "-",
                f"{used / total[f'size{k}.n_cols']:.2f}",
                f"{total[f'contrib{k}.abs'] / w:.4f}",
                f"{(total[f'contrib{k}.sq'] / w) ** 0.5:.4f}",
                f"{total[f'contrib{k}.sq'] / squares:.3f}",
            ]
        )
    out.append(
        m3_report.markdown(
            [
                "|S|",
                "MAE, all moments of this size",
                "MAE, moments the rule uses (alpha != 0)",
                "MAE, moments the rule does not use",
                "share of moments the rule uses",
                "mean |contribution to rule|",
                "RMS contribution",
                "share of squared contribution",
            ],
            rows,
        )
    )
    sq = total["rule_sq"] / w
    out.append(
        m3_report.markdown(
            ["quantity", "value"],
            [
                ["rule MAE (clipped to [0, 1])", f"{total['rule_abs'] / w:.4f}"],
                ["rule RMS error", f"{sq**0.5:.4f}"],
                ["mean |signed sum of contributions|", f"{total['signed_sum_abs'] / w:.4f}"],
                [
                    "mean root-sum-of-squares of the three contributions (independent errors)",
                    f"{total['rss_sizes'] / w:.4f}",
                ],
                ["mean worst case, sum |alpha_S| |error_S|", f"{total['worst_case'] / w:.4f}"],
                ["mean sum |alpha_S| over the basis", f"{total['alpha_l1'] / w:.2f}"],
            ],
        )
    )
    pairs = []
    for j, k in ((1, 2), (1, 3), (2, 3)):
        if f"contrib{j}x{k}" in total:
            rho = (
                total[f"contrib{j}x{k}"]
                / w
                / ((total[f"contrib{j}.sq"] / w) ** 0.5 * (total[f"contrib{k}.sq"] / w) ** 0.5)
            )
            pairs.append([f"{j} and {k}", f"{rho:.2f}"])
    out.append(
        "Correlation between the contributions of different sizes (uncentred, "
        "visit-weighted); a strongly negative value means errors cancel in the rule:\n"
    )
    out.append(m3_report.markdown(["sizes", "correlation"], pairs))


def consistency_tables(out, stats) -> None:
    total, w = merged(stats), merged(stats)["weight"]
    out.append("## 4. Does one head for all moments hurt the higher orders?\n")
    out.append(
        "No separate-head model was trained, so this cannot be answered by comparison. Two "
        "things can be measured. A joint failure cannot be likelier than any of its parts: "
        "m_S <= m_(S minus one event). The exact moments always satisfy this (checked). "
        "'Violation' counts critic outputs that break it by more than 0.001. The spread is the "
        "mean absolute difference between the two ensemble heads, which are separately "
        "initialised networks on the same "
        "inputs, trained on the same targets.\n"
    )
    rows = []
    for k in (1, 2, 3):
        rows.append(
            [
                k,
                f"{total[f'size{k}.eps_abs'] / w:.4f}",
                f"{total[f'size{k}.spread'] / w:.4f}",
                f"{total[f'nest{k}.share'] / w:.3f}" if k > 1 else "-",
                f"{total[f'nest{k}.excess'] / w:.4f}" if k > 1 else "-",
            ]
        )
    out.append(
        m3_report.markdown(
            [
                "|S|",
                "moment MAE",
                "head spread",
                "share of states with a violation",
                "mean violation size",
            ],
            rows,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("collect")
    one.add_argument("--run", type=Path, required=True)
    one.add_argument("--specs", type=int, default=40)
    sub.add_parser("report")
    args = parser.parse_args()
    collect(args.run, args.specs) if args.command == "collect" else report()
