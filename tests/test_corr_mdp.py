"""CorrMDP-v0 (README section 6): dependence with fixed marginals, exact ground truth."""

import itertools

import gymnasium as gym
import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from arbiter.algo.library import exact_bank
from arbiter.envs.corr_mdp import ACTIONS, corr_mdp, success_law
from arbiter.envs.finite_mdp import moment_recursion, occupancy_lp, terminal_law
from arbiter.envs.wrappers import failed, update_slack
from arbiter.eval.rollout import exact_return_law, sample_returns, stream_rng
from arbiter.logic.formula import And, Atom, KofN, Or, Query
from arbiter.risk.certificate import certify
from conftest import cube, subsets

B = (1.5, 1.5, 1.5, 0.0)  # task i fails with fewer than 2 successes
GAIN = (0.0, 0.0, 0.0, 1.0)
TRIPLE = And(Atom(0), Atom(1), Atom(2))
PARAMS = list(itertools.product([0.35, 0.5, 0.85], [0.0, 0.4, 1.0], [-1.0, 0.0, 0.7]))


def failure_moments(law):
    """P(all tasks in S fail) for a law over success vectors."""
    fail = 1 - cube(3)
    return {S: float(law @ fail[:, sorted(S)].all(axis=1)) for S in subsets(3, 3)}


@pytest.mark.parametrize(("p", "rho", "kappa"), PARAMS)
def test_dependence_leaves_marginals_fixed(p, rho, kappa):
    law = success_law(p, rho, kappa)
    assert law.sum() == pytest.approx(1)
    assert law.min() >= -1e-12
    m = failure_moments(law)
    for i in range(3):
        assert m[frozenset({i})] == pytest.approx(1 - p)


@pytest.mark.parametrize("rho", [0.0, 0.5])
def test_kappa_changes_only_the_triple(rho):
    base = failure_moments(success_law(0.7, rho, 0.0))
    tilted = failure_moments(success_law(0.7, rho, 0.8))
    for S in base:
        if len(S) < 3:
            assert tilted[S] == pytest.approx(base[S])
    assert tilted[frozenset({0, 1, 2})] > base[frozenset({0, 1, 2})] + 0.01


def test_rho_interpolates_between_independent_and_comonotone():
    pair = frozenset({0, 1})
    assert failure_moments(success_law(0.7, 0.0, 0.0))[pair] == pytest.approx(0.09)
    assert failure_moments(success_law(0.7, 1.0, 0.0))[pair] == pytest.approx(0.3)


@pytest.mark.parametrize(("rho", "kappa"), [(-0.1, 0.0), (1.1, 0.0), (0.0, -1.1), (0.0, 1.1)])
def test_parameters_are_validated(rho, kappa):
    with pytest.raises(ValueError):
        corr_mdp(rho=rho, kappa=kappa)


def test_specification():
    mdp = corr_mdp()
    assert (mdp.d, mdp.horizon, mdp.gamma, mdp.n_states) == (4, 4, 1.0, 2)
    assert mdp.initial == (0.5, 0.5)
    assert ACTIONS == ("push", "balanced", "protect")
    expected = {"push": (0.5, 2, 0.6), "balanced": (0.7, 1, 0.3), "protect": (0.85, 0, 0.1)}
    for s, penalty in enumerate((0.0, 0.15)):
        for a, name in enumerate(ACTIONS):
            p, gain, stress = expected[name]
            outcomes = mdp.outcomes[s][a]
            assert sum(o.prob for o in outcomes) == pytest.approx(1)
            assert sum(o.prob * o.reward[0] for o in outcomes) == pytest.approx(p - penalty)
            assert {o.reward[3] for o in outcomes} == {gain}
            assert sum(o.prob for o in outcomes if o.next_state == 1) == pytest.approx(stress)


def history_policy(t, s, C):
    """Deterministic and dependent on the remaining slack."""
    return np.eye(3)[int(np.sum(C[0, :3] > 0) + s + t) % 3]


def test_recursion_forward_law_and_sampling_agree():
    mdp = corr_mdp(rho=0.4, kappa=0.5)
    basis = subsets(3, 3)
    initial, _ = moment_recursion(mdp, history_policy, [B], basis)
    Z, p = terminal_law(mdp, history_policy, [B])
    samples = sample_returns(mdp, history_policy, [B], 200_000, stream_rng("val", 0))
    for k, S in enumerate(basis):
        columns = sorted(S)
        exact = p @ np.all(Z[:, columns] <= np.array(B)[columns], axis=1)
        assert initial[k] == pytest.approx(exact, abs=1e-10)
        sampled = np.mean(np.all(samples[:, columns] <= np.array(B)[columns], axis=1))
        assert sampled == pytest.approx(exact, abs=0.005)


def lagrangian_optimum(mdp, F, delta):
    """min over lambda >= 0 of max_pi E[gain - lambda (F - delta)], by backward DP."""

    def dual(lam):
        cache = {}

        def value(t, s, c):
            if (t, s, c) not in cache:
                best = -np.inf
                for outcomes in mdp.outcomes[s]:
                    total = 0.0
                    for o in outcomes:
                        c2 = update_slack(np.array(c), o.reward, t, mdp.gamma)
                        if t + 1 == mdp.horizon:
                            future = -lam * F.evaluate(failed(c2).astype(int))
                        else:
                            future = value(t + 1, o.next_state, tuple(c2))
                        total += o.prob * (o.reward[3] + future)
                    best = max(best, total)
                cache[t, s, c] = best
            return cache[t, s, c]

        return sum(p * value(0, s, B) for s, p in enumerate(mdp.initial)) + lam * delta

    return minimize_scalar(dual, bounds=(0, 100), method="bounded", options={"xatol": 1e-9}).fun


@pytest.mark.parametrize(("F", "delta"), [(TRIPLE, 0.1), (KofN(2, *TRIPLE.args), 0.3)])
def test_occupancy_lp_matches_lagrangian_dynamic_program(F, delta):
    mdp = corr_mdp(rho=0.3, kappa=0.5, horizon=3)
    value = occupancy_lp(mdp, [Query(F, B, delta)], GAIN)
    assert value == pytest.approx(lagrangian_optimum(mdp, F, delta), abs=1e-5)


def optimum(F, delta, rho=0.0, kappa=0.0):
    return occupancy_lp(corr_mdp(rho=rho, kappa=kappa), [Query(F, B, delta)], GAIN)


def test_optimum_ranges_from_infeasible_to_unconstrained():
    assert optimum(TRIPLE, 0.0) is None
    values = [optimum(TRIPLE, delta) for delta in (0.01, 0.05, 0.08)]
    assert values[0] < values[1] < values[2] < 8
    assert optimum(TRIPLE, 1.0) == pytest.approx(8)


def test_dependence_moves_joint_optima_but_not_marginal_ones():
    base = {
        "single": optimum(Atom(0), 0.2),
        "all": optimum(TRIPLE, 0.1),
        "any": optimum(Or(*TRIPLE.args), 0.4),
    }
    assert optimum(Atom(0), 0.2, rho=0.8, kappa=0.5) == pytest.approx(base["single"], abs=1e-7)
    assert optimum(TRIPLE, 0.1, rho=0.8) < base["all"] - 0.1  # failures coincide more
    assert optimum(Or(*TRIPLE.args), 0.4, rho=0.8) > base["any"] + 0.1
    assert optimum(TRIPLE, 0.1, kappa=1.0) < base["all"] - 0.01


def test_certified_value_never_exceeds_the_optimum():
    mdp = corr_mdp(rho=0.5)
    policies = [lambda t, s, C, a=a: np.eye(3)[a] for a in range(3)]
    spec = type("S", (), {"budgets": np.array([B])})
    bank, utility = exact_bank(mdp, policies, [spec] * 3, [[1.5]] * 3 + [[0.0]], 3)
    for delta in (0.1, 0.2, 0.4):
        dep = certify(bank, 0.0, TRIPLE, B, delta, utility(GAIN))
        assert not dep.refused
        assert dep.value <= occupancy_lp(mdp, [Query(TRIPLE, B, delta)], GAIN) + 1e-8


def test_registered_gymnasium_environment():
    env = gym.make("arbiter.envs:CorrMDP-v0", rho=0.5, kappa=0.2)
    env.reset(seed=0)
    for step in range(4):
        _, reward, terminated, truncated, _ = env.step(0)
        assert reward.shape == (4,) and not truncated
        assert terminated == (step == 3)


def test_five_task_variant_keeps_marginals_and_lower_moments():
    base, tilted = success_law(0.7, 0.4, 0.0, n=5), success_law(0.7, 0.4, 0.9, n=5)
    fail = 1 - cube(5)
    for S in subsets(5, 5)[1:]:
        hit = fail[:, sorted(S)].all(axis=1)
        if len(S) == 1:
            assert base @ hit == pytest.approx(0.3)
        if len(S) < 5:
            assert tilted @ hit == pytest.approx(base @ hit)
    assert tilted[0] > base[0]
    mdp = corr_mdp(n_tasks=5)
    assert (mdp.d, mdp.n_actions, mdp.horizon) == (6, 3, 4)
    assert mdp.outcomes[0][0][0].reward[5] == 2.0


@pytest.mark.parametrize("n_tasks", [3, 5])
def test_batched_exact_law_matches_the_dictionary_version(n_tasks):
    mdp = corr_mdp(rho=0.4, kappa=0.5, horizon=3, n_tasks=n_tasks)
    b = np.array([1.5] * n_tasks + [0.0])

    def policy(t, s, C):
        z = np.sin(float(C.sum()) + s + t)
        return np.array([0.5 + 0.4 * z, 0.3 - 0.2 * z, 0.2 - 0.2 * z])

    def batched(t, states, slack):
        return np.stack([policy(t, s, c[None]) for s, c in zip(states, slack, strict=True)])

    Z, p = terminal_law(mdp, policy, [b])
    Z2, p2 = exact_return_law(mdp.arrays(), batched, b)
    assert p2.sum() == pytest.approx(1)
    for S in subsets(n_tasks, 3):
        columns = sorted(S)
        first = p @ np.all(Z[:, columns] <= b[columns], axis=1)
        second = p2 @ np.all(Z2[:, columns] <= b[columns] + 1e-9, axis=1)
        assert second == pytest.approx(first, abs=1e-10)
