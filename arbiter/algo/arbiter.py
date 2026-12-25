"""Tabular ARBITER, anchored variant (README section 5.1) with a fixed basis."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from arbiter.algo.dual import feasible_interval, softplus_multiplier_step
from arbiter.algo.replay import ReplayBuffer, Transition
from arbiter.envs.finite_mdp import FiniteMDP, Key, Policy, state_key
from arbiter.envs.wrappers import failed, update_slack
from arbiter.eval.rollout import stream_rng
from arbiter.logic.formula import Query
from arbiter.logic.mobius import mobius
from arbiter.risk.features import feature_matrix


@dataclass(frozen=True)
class Spec:
    """One training specification: a preference and its queries."""

    omega: tuple[float, ...]
    queries: tuple[Query, ...]

    @property
    def budgets(self) -> np.ndarray:
        return np.array([q.b for q in self.queries], dtype=float)


@dataclass(frozen=True)
class TabularConfig:
    episodes_per_iteration: int = 8
    batch_size: int = 64
    replay_size: int = 100_000
    exploration: float = 0.3
    critic_rate_exponent: float = 0.7  # step size visits^-exponent
    actor_rate: float = 0.5
    temperature: float = 0.02
    multiplier_rate: float = 0.1
    dual_every: int = 10  # iterations between LP solves when the basis is insufficient


@dataclass
class _Entry:
    logits: np.ndarray  # (A,)
    m: np.ndarray  # (A, queries, basis)
    q: np.ndarray  # (A, d)
    visits: np.ndarray  # (A,)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = np.exp(x - x.max())
    return z / z.sum()


class TabularArbiter:
    def __init__(
        self,
        mdp: FiniteMDP,
        spec: Spec,
        *,
        order: int,
        seed: int,
        config: TabularConfig | None = None,
    ) -> None:
        self.mdp, self.spec, self.config = mdp, spec, config or TabularConfig()
        self.basis = [
            frozenset(c) for k in range(order + 1) for c in itertools.combinations(range(mdp.d), k)
        ]
        self.rng = stream_rng("train", seed)
        self.replay = ReplayBuffer(self.config.replay_size)
        self.table: dict[Key, _Entry] = {}
        n = len(spec.queries)
        self.theta = np.zeros(n)
        self.lam = np.full(n, np.log(2.0))
        self.y = np.zeros((n, len(self.basis)))
        # alpha(F) is the exact decoder when the basis contains its support.
        self.alpha: list[np.ndarray | None] = []
        for j, query in enumerate(spec.queries):
            coefficients = mobius(query.F, mdp.d)
            if set(coefficients) <= set(self.basis):
                self.alpha.append(np.array([coefficients.get(S, 0) for S in self.basis], float))
                self.y[j] = self.alpha[j]
            else:
                self.alpha.append(None)
        self.iteration = 0
        self._risk = [0.0] * n

    def _entry(self, key: Key) -> _Entry:
        if key not in self.table:
            A, n = self.mdp.n_actions, len(self.spec.queries)
            self.table[key] = _Entry(
                np.zeros(A),
                np.full((A, n, len(self.basis)), 0.5),
                np.zeros((A, self.mdp.d)),
                np.zeros(A),
            )
        return self.table[key]

    def policy(self, t: int, s: int, C: np.ndarray) -> np.ndarray:
        entry = self.table.get(state_key(t, s, C))
        if entry is None:
            return np.full(self.mdp.n_actions, 1 / self.mdp.n_actions)
        return _softmax(entry.logits)

    def freeze(self) -> Policy:
        """Greedy snapshot of the actor; unseen states act uniformly."""
        chosen = {key: int(np.argmax(e.logits)) for key, e in self.table.items()}
        A = self.mdp.n_actions

        def frozen(t: int, s: int, C: np.ndarray) -> np.ndarray:
            a = chosen.get(state_key(t, s, C))
            return np.full(A, 1 / A) if a is None else np.eye(A)[a]

        return frozen

    def initial_moments(self, query: int) -> np.ndarray:
        """m_S at the initial states under the current actor."""
        C0 = self.spec.budgets
        total = np.zeros(len(self.basis))
        for s, p in enumerate(self.mdp.initial):
            if p > 0:
                entry = self._entry(state_key(0, s, C0))
                total += p * _softmax(entry.logits) @ entry.m[:, query]
        return total

    def _collect(self) -> None:
        mdp, eps = self.mdp, self.config.exploration
        for _ in range(self.config.episodes_per_iteration):
            s = int(self.rng.choice(mdp.n_states, p=mdp.initial))
            C, prefix = self.spec.budgets, np.zeros(mdp.d)
            for t in range(mdp.horizon):
                probs = (1 - eps) * self.policy(t, s, C) + eps / mdp.n_actions
                a = int(self.rng.choice(mdp.n_actions, p=probs))
                outcomes = mdp.outcomes[s][a]
                o = outcomes[self.rng.choice(len(outcomes), p=[x.prob for x in outcomes])]
                r = np.array(o.reward, dtype=float)
                terminal = o.done or t + 1 == mdp.horizon
                self.replay.add(Transition(t, s, a, r, o.next_state, terminal, prefix))
                if terminal:
                    break
                C = update_slack(C, r, t, mdp.gamma)
                prefix = prefix + mdp.gamma**t * r
                s = o.next_state

    def _update_critics(self, batch: list[Transition]) -> set[Key]:
        visited = set()
        for x in batch:
            C = self.spec.budgets - x.prefix  # relabeled slack, reachable by construction
            C2 = update_slack(C, x.reward, x.t, self.mdp.gamma)
            key = state_key(x.t, x.s, C)
            entry = self._entry(key)
            if x.terminal:
                m_target = feature_matrix(failed(C2), self.basis)
                q_target = x.reward
            else:
                following = self._entry(state_key(x.t + 1, x.next_state, C2))
                pi = _softmax(following.logits)
                m_target = np.tensordot(pi, following.m, axes=1)
                q_target = x.reward + self.mdp.gamma * pi @ following.q
            entry.visits[x.a] += 1
            rate = entry.visits[x.a] ** -self.config.critic_rate_exponent
            entry.m[x.a] += rate * (m_target - entry.m[x.a])
            entry.q[x.a] += rate * (q_target - entry.q[x.a])
            visited.add(key)
        return visited

    def _update_multipliers(self) -> None:
        for j, query in enumerate(self.spec.queries):
            m0 = self.initial_moments(j)
            alpha = self.alpha[j]
            if alpha is not None:
                risk = float(np.clip(alpha @ m0, 0, 1))
            elif self.iteration % self.config.dual_every == 0:
                m_hat = dict(zip(self.basis, np.clip(m0, 0, 1), strict=True))
                result, _ = feasible_interval(query.F, self.basis, m_hat, self.mdp.d)
                self.y[j] = [result.dual_upper.get(S, 0.0) for S in self.basis]
                risk = result.U
                self._risk[j] = risk
            else:
                risk = self._risk[j]
            self.theta[j], self.lam[j] = softplus_multiplier_step(
                self.theta[j], risk=risk, delta=query.delta, rate=self.config.multiplier_rate
            )

    def _update_actor(self, keys: set[Key]) -> None:
        eta, tau = self.config.actor_rate, self.config.temperature
        omega = np.array(self.spec.omega)
        for key in keys:
            entry = self.table[key]
            penalty = np.einsum("j,ajk,jk->a", self.lam, entry.m, self.y)
            gain = entry.q @ omega - penalty
            # Mirror ascent with entropy: the fixed point is softmax(gain / tau).
            entry.logits = (1 - eta * tau) * entry.logits + eta * gain

    def train(self, iterations: int) -> None:
        for _ in range(iterations):
            self._collect()
            keys = self._update_critics(self.replay.sample(self.rng, self.config.batch_size))
            self._update_multipliers()
            self._update_actor(keys)
            self.iteration += 1
