"""README section 8.4: closure and slack."""

import itertools

import numpy as np
import pytest

from arbiter.envs.finite_mdp import FiniteMDP, Outcome, moment_recursion, terminal_law
from arbiter.envs.wrappers import failed, update_budget, update_slack
from conftest import subsets


def random_mdp(seed, d=3, horizon=4, gamma=0.9, n_states=3, n_actions=2):
    rng = np.random.default_rng(seed)
    outcomes = []
    for _ in range(n_states):
        row = []
        for _ in range(n_actions):
            probs = rng.dirichlet(np.ones(2))
            row.append(
                tuple(
                    Outcome(
                        float(p),
                        int(rng.integers(n_states)),
                        tuple(rng.integers(0, 3, size=d) / 2),
                        bool(rng.random() < 0.1),  # early termination
                    )
                    for p in probs
                )
            )
        outcomes.append(tuple(row))
    initial = tuple(rng.dirichlet(np.ones(n_states)))
    return FiniteMDP(initial, tuple(outcomes), d=d, horizon=horizon, gamma=gamma)


def budget_policy(t, s, C):
    """Stochastic and dependent on the remaining slack."""
    z = float(C.sum()) * 3.7 + s + 0.5 * t
    p = 0.1 + 0.8 * (np.sin(z) + 1) / 2
    return np.array([p, 1 - p])


def enumerate_trajectories(mdp, policy, b):
    """Independent brute force: (probability, return) of every trajectory."""

    def walk(t, s, C, Z, prob):
        for a, pa in enumerate(policy(t, s, C)):
            for o in mdp.outcomes[s][a]:
                r = np.array(o.reward)
                Z2, p = Z + mdp.gamma**t * r, prob * pa * o.prob
                if o.done or t + 1 == mdp.horizon:
                    yield p, Z2
                else:
                    yield from walk(t + 1, o.next_state, C - mdp.gamma**t * r, Z2, p)

    for s, p in enumerate(mdp.initial):
        yield from walk(0, s, np.array([b], dtype=float), np.zeros(mdp.d), p)


@pytest.mark.parametrize("seed", range(5))
def test_moment_recursion_equals_enumeration(seed):
    mdp = random_mdp(seed)
    b = np.array([1.0, 1.5, 0.5])
    basis = subsets(3, 3)
    initial, _ = moment_recursion(mdp, budget_policy, [b], basis)
    paths = list(enumerate_trajectories(mdp, budget_policy, b))
    assert sum(p for p, _ in paths) == pytest.approx(1)
    for k, S in enumerate(basis):
        truth = sum(p for p, Z in paths if all(Z[i] <= b[i] + 1e-9 for i in S))
        assert initial[k] == pytest.approx(truth, abs=1e-10)


def test_forward_law_matches_enumeration():
    mdp, b = random_mdp(9), np.array([1.0, 1.0, 1.0])
    Z, p = terminal_law(mdp, budget_policy, [b])
    paths = list(enumerate_trajectories(mdp, budget_policy, b))
    assert p @ Z == pytest.approx(sum(q * z for q, z in paths))


@pytest.mark.parametrize("gamma", [1.0, 0.9, 0.5])
def test_slack_and_budget_agree_including_ties(gamma):
    rng = np.random.default_rng(0)
    ties = 0
    for trial in range(500):
        T = int(rng.integers(1, 9))
        rewards = rng.integers(-3, 4, size=(T, 3)) / 10  # not exact in binary
        Z = sum(gamma**t * rewards[t] for t in range(T))
        offset = rng.integers(-1, 2, size=3) * 0.05 if trial % 2 else np.zeros(3)
        b0 = np.round(Z, 12) + offset
        c, b = b0.copy(), b0.copy()
        for t in range(T):
            c = update_slack(c, rewards[t], t, gamma)
            b = update_budget(b, rewards[t], gamma)
        expected = offset >= 0  # a tie is a failure
        np.testing.assert_array_equal(failed(c), expected)
        np.testing.assert_array_equal(failed(b * gamma**T), expected)
        ties += int(np.sum(offset == 0))
    assert ties > 100


def test_returns_that_tie_the_grid_count_as_failures():
    from arbiter.risk.certificate import BankMoments

    Z = np.array([[sum([0.1, 0.2])]])  # 0.30000000000000004
    bank = BankMoments.from_returns([Z], [[0.3]], 1)
    assert bank.moments[frozenset({0})][0, 0] == 1.0


def test_moments_for_every_subset_of_two_queries():
    mdp = random_mdp(1)
    b = [np.array([1.0, 1.5, 0.5]), np.array([0.5, 0.5, 2.0])]
    for i, j in itertools.permutations(range(2)):
        initial, _ = moment_recursion(
            mdp, lambda t, s, C: np.array([0.5, 0.5]), [b[i], b[j]], subsets(3, 3), query=1
        )
        alone, _ = moment_recursion(
            mdp, lambda t, s, C: np.array([0.5, 0.5]), [b[j]], subsets(3, 3)
        )
        np.testing.assert_allclose(initial, alone, atol=1e-12)
