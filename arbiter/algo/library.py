"""Moments and utilities of a frozen policy library (README section 5.3)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from arbiter.algo.arbiter import Spec
from arbiter.envs.finite_mdp import FiniteMDP, MDPArrays, Policy, terminal_law
from arbiter.eval.rollout import BatchPolicy, exact_return_law, sample_returns, stream_rng
from arbiter.risk.certificate import BankMoments

Utility = Callable[[Sequence[float]], np.ndarray]


def exact_bank(
    mdp: FiniteMDP,
    policies: Sequence[Policy],
    specs: Sequence[Spec],
    grid: Sequence[Sequence[float]],
    order: int,
) -> tuple[BankMoments, Utility]:
    """Exact moments (use eta = 0) and a function omega -> utility of each policy."""
    laws = [terminal_law(mdp, pi, s.budgets) for pi, s in zip(policies, specs, strict=True)]
    means = np.array([p @ Z for Z, p in laws])
    return BankMoments.from_laws(laws, grid, order), lambda omega: means @ np.asarray(omega)


def sampled_bank(
    mdp: FiniteMDP,
    policies: Sequence[Policy],
    specs: Sequence[Spec],
    grid: Sequence[Sequence[float]],
    order: int,
    n_episodes: int,
    seed: int,
) -> tuple[BankMoments, Utility]:
    """Empirical moments from fresh certification episodes."""
    returns = [
        sample_returns(mdp, pi, s.budgets, n_episodes, stream_rng("certify", seed, j))
        for j, (pi, s) in enumerate(zip(policies, specs, strict=True))
    ]
    means = np.array([Z.mean(axis=0) for Z in returns])
    bank = BankMoments.from_returns(returns, grid, order)
    return bank, lambda omega: means @ np.asarray(omega)


def sample_library(
    mdp: MDPArrays,
    policies: Sequence[tuple[BatchPolicy, np.ndarray]],
    n_episodes: int,
    seed: int,
) -> list[np.ndarray]:
    """Fresh certification returns, (n_episodes, d), for each frozen (policy, budget) pair.

    A policy is conditioned on its own budget. Episodes are drawn from the policy's exact
    return law, which has the distribution of independent rollouts.
    """
    returns = []
    for j, (policy, b) in enumerate(policies):
        Z, p = exact_return_law(mdp, policy, b)
        counts = stream_rng("certify", seed, j).multinomial(n_episodes, p / p.sum())
        returns.append(np.repeat(Z, counts, axis=0))
    return returns


def bank_from_returns(
    returns: Sequence[np.ndarray], grid: Sequence[Sequence[float]], order: int
) -> tuple[BankMoments, Utility]:
    """Moments of the first len(grid) objectives, and utilities over all of them.

    Objectives past the grid carry no failure events (the gain), so they are left out of
    the union bound.
    """
    bank = BankMoments.from_returns([Z[:, : len(grid)] for Z in returns], grid, order)
    means = np.array([Z.mean(axis=0) for Z in returns])
    return bank, lambda omega: means @ np.asarray(omega)
