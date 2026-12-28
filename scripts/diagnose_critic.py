"""M3 task B1: where the critic error comes from, on the finished runs. No training.

python scripts/diagnose_critic.py --run results/<run_id>

For every training specification of the gate check, the true value of each moment and of the
rule is computed by backward induction at every augmented state the policy reaches, and
compared with the critic. Writes results/m3_diagnosis/critic_<method>_s<seed>.parquet
(errors by group) and residuals_<method>_s<seed>.parquet (Bellman residuals, for B3).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from arbiter.algo.preferences import draw_preferences
from arbiter.envs.wrappers import failed
from arbiter.eval import runs
from arbiter.eval.rollout import stream_rng, unique_rows
from arbiter.logic.mobius import mobius

ROOT = Path(__file__).parents[1]
OUT = ROOT / "results" / "m3_diagnosis"
BINS = ["0", "(0,0.01)", "[0.01,0.05)", "[0.05,0.2)", "[0.2,0.8)", "[0.8,1)", "1"]


def bin_of(p):
    index = 1 + np.searchsorted([0.01, 0.05, 0.2, 0.8], p, side="right")
    index[p <= 1e-12] = 0
    index[p >= 1 - 1e-12] = 6
    return index


def reachable(mdp, policy, b):
    """Augmented states by step, with visit mass, policy and transitions to the next step."""
    states = np.flatnonzero(mdp.initial > 0)
    slack, mass, layers = np.tile(b, (len(states), 1)), mdp.initial[states], []
    for t in range(mdp.horizon):
        probs = policy(t, states, slack)
        # Every action is kept, for the residual of each (state, action).
        i, a, k = np.nonzero(mdp.prob[states] > 0)
        s = states[i]
        slack2 = slack[i] - mdp.gamma**t * mdp.reward[s, a, k]
        ends = mdp.done[s, a, k] | (t + 1 == mdp.horizon)
        layer = dict(states=states, slack=slack, mass=mass, probs=probs, i=i, a=a, ends=ends)
        layer["p"], layer["slack2"] = mdp.prob[s, a, k], slack2
        layers.append(layer)
        keys = np.column_stack([mdp.next_state[s, a, k][~ends], np.round(slack2[~ends], 9) + 0.0])
        if not len(keys):
            break
        merged, child = unique_rows(keys)
        layer["child"] = child
        flow = mass[i] * probs[i, a] * layer["p"]
        states, slack = merged[:, 0].astype(np.int64), merged[:, 1:]
        mass = np.bincount(child, weights=flow[~ends], minlength=len(merged))
    return layers


def backward(layers, terminal, n_actions, predicted=None):
    """Exact state values by step. With `predicted` values, targets of the next step's ones."""
    following, exact, targets = None, [], []
    for t in range(len(layers) - 1, -1, -1):
        L = layers[t]
        end_values = terminal(L["slack2"][L["ends"]])
        n, width = len(L["states"]), end_values.shape[1] if len(end_values) else following.shape[1]

        def expect(values_next, L=L, end_values=end_values, n=n, width=width):
            # One column at a time: a layer has millions of transitions.
            index = L["i"] * n_actions + L["a"]
            column = np.empty(len(L["i"]))
            q = np.empty((n, n_actions, width))
            for m in range(width):
                column[L["ends"]] = end_values[:, m]
                if "child" in L:
                    column[~L["ends"]] = values_next[L["child"], m]
                total = np.bincount(index, weights=L["p"] * column, minlength=n * n_actions)
                q[:, :, m] = total.reshape(n, n_actions)
            return q

        q = expect(following)
        following = np.einsum("sa,sam->sm", L["probs"], q)
        exact.append(following)
        if predicted is not None:
            after = predicted[t + 1] if t + 1 < len(layers) else None
            targets.append(expect(after))
    return exact[::-1], targets[::-1]


def critic(model, omega, query, layer, t):
    """Critic output for each action, heads averaged: (states, actions, outputs)."""
    n = len(layer["states"])
    with torch.no_grad():
        embedding = model.encoder(query.F, model._tensor(layer["slack"]))
        x = model._features(
            layer["states"],
            layer["slack"],
            np.full(n, t),
            np.tile(omega, (n, 1)),
            embedding,
            np.full(n, query.delta),
        )
        return torch.sigmoid(model.moments(x)).mean(0).cpu().numpy().astype(float)


def members(sets, d):
    """One row per basis subset: which tasks it holds."""
    return np.array([[i in S for i in range(d)] for S in sets], bool).reshape(len(sets), d)


def terminal_values(F, member, slack):
    """Moments of the basis, then the rule, at the end of an episode."""
    fails = failed(slack)
    moments = np.all(fails[:, None, :] | ~member[None], axis=2)
    return np.column_stack([moments, F.evaluate(fails.astype(int))[:, None]]).astype(float)


class Groups:
    """Weighted error sums by (kind, size, steps to go, probability bin, preference)."""

    def __init__(self) -> None:
        self.sums: dict[tuple, np.ndarray] = {}
        self.residuals: list[tuple] = []

    def add(self, kind, size, steps, weight, truth, estimate, gain_only):
        bins = bin_of(truth)
        error = estimate - truth
        for b in np.unique(bins):
            at = bins == b
            key = (kind, int(size), steps, BINS[b], gain_only)
            row = [
                weight[at].sum(),
                (weight * np.abs(error))[at].sum(),
                (weight * error)[at].sum(),
                (weight * truth)[at].sum(),
            ]
            self.sums[key] = self.sums.get(key, np.zeros(4)) + row

    def table(self) -> pd.DataFrame:
        columns = ["kind", "size", "steps_to_go", "bin", "gain_only"]
        columns += ["weight", "abs_error", "signed_error", "truth"]
        return pd.DataFrame([(*k, *v) for k, v in self.sums.items()], columns=columns)

    def residual_table(self) -> pd.DataFrame:
        columns = ["spec", "t", "size", "output", "xi", "sup_error", "mean_error"]
        return pd.DataFrame(self.residuals, columns=columns)


def compare(model, sets, spec, omega, query, layers, exact, gain_only, groups):
    """Add one specification's errors to `groups`; return (exact, estimated) initial risk.

    `exact` has the moments of `sets` and then the rule; `sets` is empty for a query critic.
    """
    mdp, d = model.mdp, model.d
    member, sizes = members(sets, d), np.array([len(S) for S in sets])
    columns = slice(0, len(sets)) if sets else slice(-1, None)
    own = [values[:, columns] for values in exact]
    outputs = [critic(model, omega, query, L, t) for t, L in enumerate(layers)]
    states = [np.einsum("sa,sam->sm", L["probs"], q) for L, q in zip(layers, outputs, strict=True)]

    def terminal(slack):
        return terminal_values(query.F, member, slack)[:, columns]

    _, targets = backward(layers, terminal, model.n_actions, states)
    alpha = np.array([mobius(query.F, d).get(S, 0) for S in sets], float)
    order = len(query.F.variables())
    for t, L in enumerate(layers):
        steps = mdp.horizon - t
        w = L["mass"] / L["mass"].sum()
        rule = states[t] @ alpha if sets else states[t][:, 0]
        groups.add("rule", order, steps, w, exact[t][:, -1], np.clip(rule, 0, 1), gain_only)
        for size in np.unique(sizes):
            cols = np.flatnonzero(sizes == size)
            weight = np.repeat(w, len(cols)) / len(cols)
            truth, estimate = exact[t][:, cols].ravel(), states[t][:, cols].ravel()
            groups.add("moment", size, steps, weight, truth, estimate, gain_only)
        xi = np.abs(outputs[t] - targets[t]).max(axis=(0, 1))  # sup over (x, a)
        deviation = np.abs(states[t] - own[t])
        for m in range(len(xi)):
            size = int(sizes[m]) if sets else order
            worst, mean = float(deviation[:, m].max()), float((w * deviation[:, m]).sum())
            groups.residuals.append((int(spec), t, size, m, xi[m], worst, mean))
    start = layers[0]["mass"]
    first = start @ states[0]
    estimate = first @ alpha if sets else first[0]
    return float(start @ exact[0][:, -1]), float(np.clip(estimate, 0, 1))


def main(run: Path) -> None:
    cfg, model = runs.load_run(run, ROOT / "splits")
    sets = model.basis if cfg["kind"] == "arbiter_anchored" else []
    mdp, d = model.mdp, model.d
    queries = runs.training_queries(ROOT / "splits", cfg["env"])
    metrics = pd.read_parquet(run / "metrics.parquet")
    rng = stream_rng("val", cfg["seed"])  # the draws of the gate check
    count = cfg["gate_specs"] or len(queries)
    picked = rng.choice(len(queries), min(count, len(queries)), replace=False)
    omegas = draw_preferences(rng, len(picked), model.gain, model.config.gain_fraction)
    if not np.array_equal(picked, metrics.spec.to_numpy()):
        raise RuntimeError("the gate specifications could not be reproduced")

    groups, member = Groups(), members(sets, d)
    for number, (spec, omega) in enumerate(zip(picked, omegas, strict=True)):
        query = queries[spec]
        layers = reachable(mdp, model.batch_policy(omega, query), np.array(query.b, float))

        def terminal(slack, F=query.F):
            return terminal_values(F, member, slack)

        exact, _ = backward(layers, terminal, model.n_actions)
        gain_only = bool(np.array_equal(omega, model.gain))
        risk, estimate = compare(model, sets, spec, omega, query, layers, exact, gain_only, groups)
        # The rule's risk at the start must reproduce what the training run recorded.
        recorded = metrics.iloc[number]
        if abs(risk - recorded.risk_exact) > 1e-6 or abs(estimate - recorded.risk_estimate) > 1e-4:
            raise RuntimeError(f"spec {spec}: {risk} / {estimate} differ from the run record")
        if number % 20 == 0:
            print(f"{run.name}: {number + 1}/{len(picked)}", flush=True)

    tag = f"{cfg['method']}_s{cfg['seed']}"
    labels = {"run": run.name, "seed": cfg["seed"], "method": cfg["method"]}
    groups.table().assign(**labels).to_parquet(OUT / f"critic_{tag}.parquet")
    groups.residual_table().assign(**labels).to_parquet(OUT / f"residuals_{tag}.parquet")
    print(f"{run.name}: done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    main(parser.parse_args().run)
