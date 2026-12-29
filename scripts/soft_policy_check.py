"""Does the actor's regularization alone explain the single-rule failures? No training.

For each rule of scripts/one_rule.py, solve exactly for the policy that the actor objective
of arbiter/algo/neural.py prefers in every augmented state, given exact values:

    sum_a pi(a) [ (gain(a) - lam * risk(a)) / (1 + lam) - T log pi(a) ] - kappa mean_a z_a^2,

pi = softmax(z), by backward induction, for a range of multipliers lam. T is the temperature
and kappa the logit penalty of NeuralConfig; each is also switched off on its own. The
penalty is applied state by state, which a shared network only approximates.

PYTHONPATH=.:scripts python scripts/soft_policy_check.py
"""

import itertools

import numpy as np
import pandas as pd
import torch
from one_rule import METHODS, OUT, choose_rules, environment
from scipy.optimize import linprog

from arbiter.algo.neural import NeuralConfig
from arbiter.eval.optimum import min_failure_probability
from arbiter.eval.runs import make_mdp

RESULTS = OUT.parent
CFG = NeuralConfig()
VARIANTS = {
    "as trained": (CFG.temperature, CFG.logit_penalty),
    "no logit penalty": (CFG.temperature, 0.0),
    "no entropy bonus": (0.0, CFG.logit_penalty),
    "neither": (0.0, 0.0),
}
MULTIPLIERS = (0, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 35, 51)
CAP = 3  # this many successes never fails a threshold of at most 2.5


def preferred(score, temperature, penalty):
    """The policy maximizing the actor objective, per row of `score` (N, A)."""
    n_actions = score.shape[1]
    if penalty == 0:
        if temperature == 0:
            return np.eye(n_actions)[score.argmax(1)]
        z = (score - score.max(1, keepdims=True)) / temperature
        return np.exp(z) / np.exp(z).sum(1, keepdims=True)
    c = torch.as_tensor(score)
    # Not concave in the logits, so ascend from several starts and keep the best.
    starts = torch.cat([torch.zeros(1, n_actions), 4 * torch.eye(n_actions) - 2]).double()
    z = starts[:, None].repeat(1, len(c), 1).requires_grad_()

    def objective():
        log_pi = torch.log_softmax(z, dim=2)
        inside = (log_pi.exp() * (c - temperature * log_pi)).sum(2)
        return inside - penalty * z.pow(2).mean(2)

    optimizer = torch.optim.Adam([z], lr=0.1)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 1500)
    for _ in range(1500):
        optimizer.zero_grad()
        (-objective().sum()).backward()
        optimizer.step()
        schedule.step()
    with torch.no_grad():
        best = objective().argmax(0)
        return torch.softmax(z, dim=2)[best, torch.arange(len(c))].numpy()


def solve(mdp, query, lam, temperature, penalty):
    """(P(F), E[gain]) of the preferred policy from the initial distribution."""
    n = mdp.reward.shape[-1] - 1
    b = np.array(query.b[:n])
    counts = np.array(list(itertools.product(range(CAP + 1), repeat=n)))
    place = (CAP + 1) ** np.arange(n - 1, -1, -1)
    end = query.F.evaluate((counts <= b + 1e-9).astype(int)).astype(float)
    n_states, n_actions, n_outcomes = mdp.prob.shape
    risk = np.repeat(end[None], n_states, axis=0)  # (S, C)
    gain = np.zeros_like(risk)
    for _ in range(mdp.horizon):
        q_risk = np.zeros((n_states, len(counts), n_actions))
        q_gain = np.zeros_like(q_risk)
        for s, a, k in itertools.product(range(n_states), range(n_actions), range(n_outcomes)):
            p = mdp.prob[s, a, k]
            if p == 0:
                continue
            step = mdp.reward[s, a, k, :n].astype(int)
            after = np.minimum(counts + step, CAP) @ place
            s2 = mdp.next_state[s, a, k]
            q_risk[s, :, a] += p * risk[s2, after]
            q_gain[s, :, a] += p * (mdp.reward[s, a, k, n] + gain[s2, after])
        score = (q_gain - lam * q_risk) / (1 + lam)
        pi = preferred(score.reshape(-1, n_actions), temperature, penalty).reshape(score.shape)
        risk, gain = (pi * q_risk).sum(2), (pi * q_gain).sum(2)
    return float(mdp.initial @ risk[:, 0]), float(mdp.initial @ gain[:, 0])


def collect():
    env = environment(METHODS[0])[1]
    mdp, n = make_mdp(env), env["n_tasks"]
    bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    rows, floors = [], {}
    for rule, query, best in choose_rules(env):
        table = query.F.evaluate(bits)[None]
        floors[rule] = float(min_failure_probability(mdp, table, np.array([query.b[:n]]))[0])
        # The exact solver must agree with the unregularized limit before it is trusted.
        if abs(solve(mdp, query, 1e7, 0.0, 0.0)[0] - floors[rule]) > 1e-6:
            raise AssertionError("the backward induction misses the smallest risk")
        for variant, (temperature, penalty) in VARIANTS.items():
            for lam in MULTIPLIERS:
                p, g = solve(mdp, query, lam, temperature, penalty)
                rows.append(
                    {"rule": rule, "variant": variant, "lam": lam, "risk": p, "return": g}
                    | {"delta": query.delta, "best_return": best, "lowest_risk": floors[rule]}
                )
            print(f"{rule}, {variant} done", flush=True)
    return pd.DataFrame(rows)


def report(data, trained):
    lines = [
        "# Is the actor's regularization enough to cause the single-rule failures?",
        "",
        "Generated by `scripts/soft_policy_check.py`: exact values, no training. 'At 51' uses",
        "the multiplier the failed runs ended near. 'Best within limit' is the highest return",
        "over the multipliers tried whose risk keeps the limit.",
    ]
    for rule, part in data.groupby("rule", sort=False):
        first, seen = part.iloc[0], trained[trained.rule == rule]
        lines += [
            "",
            f"## {rule}: limit {first.delta}, lowest possible risk {first.lowest_risk:.3f}, "
            f"best return within limit {first.best_return:.2f}",
            "",
            f"Trained sampled actors: risk {seen.risk_sampled.mean():.3f}, return "
            f"{seen.return_sampled.mean():.2f}, multiplier {seen.multiplier.mean():.1f}.",
            "",
            "| policy | risk at 51 | return at 51 | best within limit (multiplier) |",
            "|---|---|---|---|",
        ]
        for variant in VARIANTS:
            rows = part[part.variant == variant]
            top = rows[rows.lam == max(MULTIPLIERS)].iloc[0]
            within = rows[rows.risk <= rows.delta + 1e-9]
            if len(within):
                pick = within.loc[within["return"].idxmax()]
                cell = f"{pick['return']:.2f} ({pick.lam:g})"
            else:
                cell = "none keeps it"
            lines.append(f"| {variant} | {top.risk:.3f} | {top['return']:.2f} | {cell} |")
    return "\n".join(lines) + "\n"


def mixed(data):
    """Best return within the limit when two of the policies may be mixed per episode."""
    lines = ["", "## Mixing two policies per episode", ""]
    lines += ["| rule | policy | best within limit | share of best possible |", "|---|---|---|---|"]
    for (rule, variant), part in data.groupby(["rule", "variant"], sort=False):
        p, g = part["risk"].to_numpy(), part["return"].to_numpy()
        first = part.iloc[0]
        found = linprog(-g, A_ub=[p], b_ub=[first.delta], A_eq=[np.ones(len(p))], b_eq=[1.0])
        if found.success:
            value = -found.fun
            lines.append(f"| {rule} | {variant} | {value:.2f} | {value / first.best_return:.0%} |")
        else:
            lines.append(f"| {rule} | {variant} | none keeps it | - |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = collect()
    trained = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("*_s?.parquet"))])
    trained = trained[trained.iteration == trained.iteration.max()]
    data.to_parquet(RESULTS / "soft_policy.parquet")
    (RESULTS / "soft_policy.md").write_text(report(data, trained) + mixed(data), encoding="utf-8")
    print((RESULTS / "soft_policy.md").read_text(encoding="utf-8"))
