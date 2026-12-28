"""Tables of results/m3_diagnosis/ from the files written by diagnose_certificates.py and
diagnose_critic.py. Mean over seeds with a 95% t interval across seeds.

Rule for freezing the margin type, fixed before the tables were first produced: per method,
using validation rows only, among margins that also cover unseen queries, take the lowest
refusal rate among those whose violation rate is at most zeta; ties by the smaller mean
margin. Certified and calibrated margins are chosen separately.

python scripts/m3_report.py
"""

from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

OUT = Path(__file__).parents[1] / "results" / "m3_diagnosis"
ZETA = 0.05
METHODS = ["bank", "arbiter_b3", "arbiter_full"]
BIN_ORDER = ["0", "(0,0.01)", "[0.01,0.05)", "[0.05,0.2)", "[0.2,0.8)", "[0.8,1)", "1"]


def ci(values, digits=3):
    x = np.asarray(values, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return "-" if not len(x) else f"{x[0]:.{digits}f}"
    half = student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return f"{x.mean():.{digits}f} ±{half:.{digits}f}"


def markdown(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def per_seed(table):
    def one(g):
        feasible = g.feasible_any.astype(bool)
        library = g.feasible_library.astype(bool)
        refused = g.refused.astype(bool)
        return pd.Series(
            {
                "mean_margin": g.mean_margin.mean(),
                "refused": refused.mean(),
                "refused_if_feasible": refused[feasible].mean(),
                "refused_if_infeasible": refused[~feasible].mean(),
                "correct_refusals": (refused & ~library).mean(),
                "unnecessary_refusals": (refused & library).mean(),
                "violated": g.violated.mean(),
                "value": g.value.mean(),
                "tighter": g.tighter_than_bank.mean(),
                "bound_misses": g.bound_misses.mean(),
                "infeasible_lp": g.infeasible_lp.mean(),
            }
        )

    keys = ["phase", "method", "margin", "seed"]
    return pd.DataFrame(
        [dict(zip(keys, k, strict=True)) | one(g).to_dict() for k, g in table.groupby(keys)]
    )


def certificate_tables(out):
    raw = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob("certificates_s*.parquet"))])
    seeds = per_seed(raw)
    seeds.to_csv(OUT / "certificates_by_seed.csv", index=False)
    means = seeds.groupby(["phase", "method", "margin"]).mean(numeric_only=True)

    frozen = []
    for method in METHODS:
        for kind in ("certified", "calibrated"):
            val = means.loc[("val", method), :]
            calibrated = val.index.str.endswith("_calibrated")
            keep = calibrated if kind == "calibrated" else ~calibrated & (val.index != "floor")
            keep &= ~val.index.str.startswith("boot_val")  # covers validation queries only
            candidates = val[keep & (val.violated <= ZETA)]
            best = candidates.sort_values(["refused", "mean_margin"]).index[0]
            frozen.append({"method": method, "kind": kind, "margin": best})
    frozen = pd.DataFrame(frozen)
    frozen.to_csv(OUT / "frozen_margins.csv", index=False)

    out.append("## Margin types frozen on validation\n")
    out.append(markdown(list(frozen.columns), frozen.values.tolist()))

    constants = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("constants_s*.csv"))])
    first = constants.iloc[0]
    out.append("## Classes and union bounds\n")
    out.append(
        f"Monotone rules: {first.rules}; threshold vectors: {first.thresholds}; class size per "
        f"policy: {first.class_size:,}; policies: {first.policies}; episodes per policy: "
        f"{first.episodes:,}; moment events per policy: {first.moments_b3} (order 3), "
        f"{first.moments_full} (all orders). zeta = {ZETA}.\n"
    )
    rows = [[name, ci(g.plain, 4), ci(g.studentized, 2)] for name, g in constants.groupby("class")]
    out.append(markdown(["bootstrap class", "constant", "studentized constant"], rows))

    header = [
        "method",
        "margin type",
        "mean margin",
        "refused",
        "refused, feasible",
        "refused, infeasible",
        "correct refusals",
        "unnecessary refusals",
        "violation rate",
        "upper bound below bank (share of query-policy pairs)",
        "value if accepted",
    ]
    for phase in ("val", "probe"):
        rows = []
        for (method, margin), g in seeds[seeds.phase == phase].groupby(["method", "margin"]):
            outside = phase == "probe" and margin.startswith("boot_val")
            name = margin + (" (queries outside the calibrated class)" if outside else "")
            flag = " **VIOLATION**" if g.violated.max() > 0 else ""
            rows.append(
                [
                    method,
                    name,
                    ci(g.mean_margin),
                    ci(g.refused),
                    ci(g.refused_if_feasible),
                    ci(g.refused_if_infeasible),
                    ci(g.correct_refusals),
                    ci(g.unnecessary_refusals),
                    ci(g.violated) + flag,
                    ci(g.tighter) if method != "bank" else "-",
                    ci(g.value, 2),
                ]
            )
        rows.sort(key=lambda r: (r[1], METHODS.index(r[0])))
        out.append(f"## Certificates, {phase}\n")
        queries = raw[raw.phase == phase]
        one = queries[(queries.method == "bank") & (queries.margin == "floor")]
        out.append(
            f"{one['query'].nunique()} queries, {one.seed.nunique()} libraries. Feasible for some "
            f"policy: {one.feasible_any.mean():.3f}; feasible within the library: "
            f"{one.feasible_library.mean():.3f}. Correct and unnecessary refusals are fractions "
            "of all queries and refer to the library. 'Violation rate' counts certified policies "
            "whose exact risk exceeds the limit.\n"
        )
        out.append(markdown(header, rows))

    rows = []
    for (phase, method, margin), g in seeds.groupby(["phase", "method", "margin"]):
        rows.append([phase, method, margin, ci(g.bound_misses, 5), ci(g.infeasible_lp, 5)])
    out.append("## Coverage of the per-policy bounds\n")
    out.append(
        "Share of (query, policy) pairs whose bound is below the exact risk. The floor has no "
        "margin, so it misses about half of them by construction.\n"
    )
    out.append(
        markdown(["phase", "method", "margin type", "bound below truth", "LP infeasible"], rows)
    )

    wins = []
    index = seeds.set_index(["phase", "method", "margin", "seed"]).sort_index()
    for (phase, method, margin), _ in seeds.groupby(["phase", "method", "margin"]):
        if method == "bank" or margin == "floor":
            continue
        studentized = "_studentized" if "studentized" in margin else ""
        reference = f"boot_all{studentized}_calibrated" if "boot_moments" in margin else margin
        ours, bank = index.loc[phase, method, margin], index.loc[phase, "bank", reference]
        difference = ours.refused - bank.refused
        rows_of = raw[raw.phase == phase].set_index(["seed", "query"])
        a = rows_of[(rows_of.method == method) & (rows_of.margin == margin)]
        b = rows_of[(rows_of.method == "bank") & (rows_of.margin == reference)]
        b = b.loc[a.index]
        both = ~a.refused.astype(bool) & ~b.refused.astype(bool)
        paired = (a.value - b.value)[both].groupby("seed").mean()
        wins.append([phase, method, margin, reference, ci(difference), ci(paired, 3)])
    out.append("## ARBITER minus return bank, same margin type, paired by seed\n")
    out.append("A negative refusal difference favours ARBITER.\n")
    out.append(
        markdown(
            [
                "phase",
                "method",
                "margin type",
                "bank margin type",
                "refusal difference",
                "value difference, queries both accept",
            ],
            wins,
        )
    )


STATES_NOTE = (
    "Mean absolute error over the augmented states each run's own policy reaches, weighted "
    "by visit probability, for the training specifications of the gate check. The two "
    "methods act differently, so they are not measured on the same states. 'Relative' is "
    "total absolute error over total true probability. The gate itself uses initial states "
    "only.\n"
)


def critic_tables(out, folder=OUT, note=STATES_NOTE):
    paths = sorted(folder.glob("critic_*.parquet"))
    if not paths:
        return
    raw = pd.concat([pd.read_parquet(p) for p in paths])
    # The empty moment is the constant 1: it has no error and would dilute the averages.
    raw = raw[(raw.kind != "moment") | (raw["size"] > 0)]
    out.append("## Critic error by group\n")
    out.append(note)

    def grouped(kind, column, order=None):
        data = raw[raw.kind == kind]
        sums = data.groupby(["method", column, "seed"])[
            ["weight", "abs_error", "signed_error", "truth"]
        ].sum()
        levels = order or sorted(data[column].unique())
        rows = []
        for level in levels:
            for method in sorted(data.method.unique()):
                if (method, level) not in sums.index.droplevel("seed"):
                    continue
                g = sums.loc[method, level]
                relative = ci(g.abs_error / g.truth) if (g.truth > 0).all() else "-"
                rows.append(
                    [
                        level,
                        method,
                        ci(g.abs_error / g.weight, 4),
                        ci(g.signed_error / g.weight, 4),
                        relative,
                        f"{g.weight.sum() / sums.loc[method].weight.sum():.3f}",
                    ]
                )
        return markdown(
            [column, "method", "MAE", "signed error", "relative", "share of weight"], rows
        )

    for title, kind, column, order in (
        ("Moments by |S| (ARBITER only)", "moment", "size", None),
        ("Moments by steps to go", "moment", "steps_to_go", None),
        ("Moments by true probability", "moment", "bin", BIN_ORDER),
        ("Rule risk by number of variables", "rule", "size", None),
        ("Rule risk by steps to go", "rule", "steps_to_go", None),
        ("Rule risk by true probability", "rule", "bin", BIN_ORDER),
        ("Rule risk by preference (gain only or Dirichlet)", "rule", "gain_only", None),
        ("Rule risk by seed", "rule", "seed", None),
        ("Moments by seed", "moment", "seed", None),
    ):
        out.append(f"### {title}\n")
        if column == "seed":
            data = raw[raw.kind == kind]
            sums = data.groupby(["method", "seed"])[["weight", "abs_error"]].sum()
            out.append(
                markdown(
                    ["method", "seed", "MAE"],
                    [[m, s, f"{r.abs_error / r.weight:.4f}"] for (m, s), r in sums.iterrows()],
                )
            )
        else:
            out.append(grouped(kind, column, order))


# Distinct monotone rules that depend on exactly j given events (Dedekind numbers, by
# inclusion and exclusion).
RULES_ON_EXACTLY = {1: 1, 2: 2, 3: 9, 4: 114}


def scale_tables(out):
    """What a class limited to rules on at most k events costs at larger d (task A3)."""
    first = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("constants_s*.csv"))]).iloc[0]
    policies, episodes = int(first.policies), int(first.episodes)

    def margin(size):
        return (np.log(2 * policies * size / ZETA) / (2 * episodes)) ** 0.5

    rows = []
    for d in (8, 12):
        for k in (3, 4):
            rules = sum(comb(d, j) * RULES_ON_EXACTLY[j] for j in range(1, k + 1))
            bank = sum(comb(d, j) * RULES_ON_EXACTLY[j] * 3**j for j in range(1, k + 1))
            events = sum(comb(d, j) * 3**j for j in range(1, k + 1))
            rows.append(
                [
                    d,
                    k,
                    f"{rules:,}",
                    f"{bank:,}",
                    f"{margin(bank):.4f}",
                    f"{events:,}",
                    f"{margin(events):.4f}",
                    sum(comb(d, j) for j in range(k + 1)),
                ]
            )
    out.append("## Requirements for d = 8 and d = 12 (computed, nothing was run)\n")
    out.append(
        f"Class: monotone rules depending on at most k events, 3 thresholds per event, "
        f"{policies} policies, {episodes:,} episodes, zeta = {ZETA}. Margins are two-sided "
        "Hoeffding radii for one number; a decoded rule adds several moment radii.\n"
    )
    header = [
        "d",
        "k",
        "rules",
        "bank union (rule, threshold)",
        "bank margin",
        "moment union (set, threshold)",
        "margin per moment",
        "moments incl. empty",
    ]
    out.append(markdown(header, rows))


if __name__ == "__main__":
    out = [
        "# M3 diagnosis: tables\n",
        "Generated by `scripts/m3_report.py`; do not edit. Validation and probe only.\n",
    ]
    certificate_tables(out)
    critic_tables(out)
    scale_tables(out)
    (OUT / "tables.md").write_text("\n".join(out))
    print(OUT / "tables.md")
