"""Neural ARBITER, anchored variant (README section 5.1), for finite MDPs, fixed basis."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from arbiter.algo.dual import feasible_interval
from arbiter.algo.preferences import draw_preferences
from arbiter.baselines.fixed_basis import fixed_basis
from arbiter.envs.finite_mdp import MDPArrays
from arbiter.envs.wrappers import failed
from arbiter.eval.rollout import BatchPolicy, stream_rng
from arbiter.logic.formula import Formula, Query
from arbiter.logic.mobius import mobius
from arbiter.logic.rewrite import widen
from arbiter.models.actor import Actor, Multiplier
from arbiter.models.moment_critic import MomentCritic
from arbiter.models.spec_encoder import SpecEncoder
from arbiter.models.utility_critic import UtilityCritic
from arbiter.risk.interval_lp import upper_vertices


@dataclass(frozen=True)
class NeuralConfig:
    hidden: int = 256
    embed: int = 64
    heads: int = 2
    batch_size: int = 256
    formulas_per_batch: int = 8
    episodes_per_iteration: int = 16
    replay_size: int = 1_000_000
    exploration: float = 0.1
    rate: float = 3e-4
    multiplier_rate: float = 1e-4
    target_rate: float = 0.005
    temperature: float = 0.02
    final_temperature: float | None = None  # linear schedule to this value; None: constant
    logit_penalty: float = 1e-2  # keeps the softmax out of its zero-gradient region
    multiplier_bounds: tuple[float, float] = (-5.0, 50.0)  # range of g
    final_rate_fraction: float = 0.1  # linear decay of critic and actor rates
    rule_loss: float = 0.0  # weight of the extra loss on the decoded risk of the batch's formula
    gain_fraction: float = 0.5  # share of gain-only preferences, the rest Dirichlet(1)
    rule_pool: str = "sum"  # how the rule encoder combines parts: "sum" or "mean"
    rule_norm: bool = False  # normalize the encoder's summaries to one size
    rule_rewrites: int = 0  # train on equivalent rules with up to this many redundant parts
    device: str = "cpu"  # networks and batches; simulation and replay stay in NumPy


def rule_loss(moments: torch.Tensor, target: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Squared error of the decoded risk. moments (heads, B, M), target (B, M), alpha (1, M)."""
    return ((moments @ alpha[0]) - (target @ alpha[0])).pow(2).mean()


class _Replay:
    """Ring buffer of transitions with the discounted reward prefix."""

    ARRAYS = ("ints", "done", "prefix", "reward")

    def __init__(self, capacity: int, d: int) -> None:
        self.ints = np.zeros((capacity, 4), dtype=np.int64)  # s, t, a, s'
        self.done = np.zeros(capacity, dtype=bool)
        self.prefix = np.zeros((capacity, d))
        self.reward = np.zeros((capacity, d))
        self.size, self.next = 0, 0

    def add(self, ints, done, prefix, reward) -> None:
        n, capacity = len(done), len(self.done)
        index = (self.next + np.arange(n)) % capacity
        self.ints[index], self.done[index] = ints, done
        self.prefix[index], self.reward[index] = prefix, reward
        self.next = (self.next + n) % capacity
        self.size = min(self.size + n, capacity)


class NeuralArbiter:
    def __init__(
        self,
        mdp: MDPArrays,
        queries: Sequence[Query],
        *,
        thresholds: Sequence[float],
        order: int,
        seed: int,
        config: NeuralConfig | None = None,
        basis: Sequence[frozenset[int]] | None = None,
    ) -> None:
        """`queries` are the training queries; budgets are relabeled from `thresholds`.

        `basis` replaces the default, every subset of the tasks up to `order`.
        """
        self.mdp, self.config = mdp, config or NeuralConfig()
        cfg = self.config
        self.n_states, self.n_actions = mdp.prob.shape[:2]
        self.d = mdp.reward.shape[-1]
        self.formulas: list[Formula] = list(dict.fromkeys(q.F for q in queries))
        self.deltas = np.array(sorted({q.delta for q in queries}))
        self.thresholds = np.array(thresholds, dtype=float)
        tasks = sorted({i for F in self.formulas for i in F.variables()})
        self.tasks = np.array(tasks)
        # Only task slacks are observed: the others decide no event and are never relabeled.
        self._observed = np.isin(np.arange(self.d), self.tasks).astype(float)
        self.basis = list(basis) if basis is not None else fixed_basis(tasks, order)
        self._member = np.array([[i in S for i in range(self.d)] for S in self.basis])
        self._alpha: dict[Formula, torch.Tensor] = {}
        # Gain objectives are those no training formula refers to.
        gain = 1.0 - self._observed
        if self.config.gain_fraction > 0 and not gain.any():
            raise ValueError("gain-only preferences need an objective outside the formulas")
        self._gain = gain / max(gain.sum(), 1.0)
        self.rng = stream_rng("train", seed)
        torch.manual_seed(seed)
        self._temperature = self.config.temperature
        self.stats: dict[str, float] = {}  # of the last update, for the run record

        inputs = self.n_states + self.d + 1 + self.d + cfg.embed + 1
        self.encoder = SpecEncoder(self.d, cfg.embed, cfg.rule_pool, cfg.rule_norm)
        self.moments = self._make_critic(inputs)  # the risk critic's network
        self.utility = UtilityCritic(inputs, self.n_actions, self.d, cfg.hidden)
        self.actor = Actor(inputs, self.n_actions, cfg.hidden)
        self.multiplier = Multiplier(self.d + cfg.embed + 1, cfg.hidden)
        for module in (self.encoder, self.moments, self.utility, self.actor, self.multiplier):
            module.to(cfg.device)
        critic_modules = [self.encoder, self.moments, self.utility]
        self._live = nn.ModuleList(critic_modules)
        self._target = copy.deepcopy(self._live).requires_grad_(False)
        self.critic_optimizer = torch.optim.Adam(self._live.parameters(), lr=cfg.rate)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg.rate)
        self.multiplier_optimizer = torch.optim.Adam(
            self.multiplier.parameters(), lr=cfg.multiplier_rate
        )
        self.replay = _Replay(cfg.replay_size, self.d)

    # ----- what the risk critic predicts (overridden by the query-critic baseline) -----

    def _make_critic(self, inputs: int) -> nn.Module:
        cfg = self.config
        return MomentCritic(inputs, self.n_actions, self._n_outputs(), cfg.hidden, cfg.heads)

    def _outputs(self, x: torch.Tensor, slack: np.ndarray, t: np.ndarray) -> torch.Tensor:
        """What `_risk` reads, per action: (B, actions, outputs). Heads averaged."""
        return torch.sigmoid(self.moments(x)).mean(0)

    def _predict(self, x: torch.Tensor, rows: torch.Tensor, actions: torch.Tensor):
        """The risk critic's prediction for the actions taken: (heads, B, moments)."""
        return self.moments(x)[:, rows, actions]

    def _critic_term(self, F, logits, slack2, ends, x2, pi2, reward):
        """The risk critic's loss on one batch, and an optional extra loss (or None)."""
        with torch.no_grad():
            terminal = self._tensor(self._terminal(F, slack2))
            # Heads are averaged for targets: decoding is not monotone in each moment.
            m2 = torch.sigmoid(self._target[1](x2)).mean(0)
            m2 = torch.einsum("ba,bam->bm", pi2, m2)
            target = torch.where(ends, terminal, m2)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, target.expand_as(logits))
        if self.config.rule_loss and self._decodes(F):
            return loss, rule_loss(torch.sigmoid(logits), target, self._coefficients(F))
        return loss, None

    def _n_outputs(self) -> int:
        return len(self.basis)

    def _terminal(self, F: Formula, slack: np.ndarray) -> np.ndarray:
        """Exact critic value at the end of an episode, shape (B, outputs)."""
        return np.all(failed(slack)[:, None, :] | ~self._member[None], axis=2)

    def _decodes(self, F: Formula) -> bool:
        return set(mobius(F, self.d)) <= set(self.basis)

    def _coefficients(self, F: Formula) -> torch.Tensor:
        """Rows W with P(F) bounded by min_w w . outputs: one row (alpha) if F is decoded.

        Otherwise the rows are the dual vertices of the upper bound, so the actor and the
        multiplier work with U, its dual held fixed (README 5.1, step 6).
        """
        if F not in self._alpha:
            if self._decodes(F):
                coefficients = mobius(F, self.d)
                rows = np.array([[coefficients.get(S, 0) for S in self.basis]])
            else:
                vertices, used = upper_vertices(F, self.basis, self.d)
                rows = np.zeros((len(vertices), len(self.basis)))
                rows[:, [self.basis.index(S) for S in used]] = vertices
            self._alpha[F] = self._tensor(rows)
        return self._alpha[F]

    def _risk(self, F: Formula, outputs: torch.Tensor) -> torch.Tensor:
        return (outputs @ self._coefficients(F).T).amin(-1)

    # ----- inputs -----

    def _tensor(self, x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.float32, device=self.config.device)

    def _features(self, s, slack, t, omega, embedding, delta) -> torch.Tensor:
        """x = (s, c, t/T, omega, embed(F), delta), with c zeroed outside the tasks."""
        state = np.eye(self.n_states)[s]
        plain = np.column_stack([state, slack * self._observed, t / self.mdp.horizon, omega])
        return torch.cat([self._tensor(plain), embedding, self._tensor(delta)[:, None]], dim=1)

    def _draw_specs(self, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Preferences, budgets (per task from the training thresholds) and limits."""
        omega = draw_preferences(self.rng, n, self._gain, self.config.gain_fraction)
        b = np.zeros((n, self.d))
        b[:, self.tasks] = self.rng.choice(self.thresholds, size=(n, len(self.tasks)))
        return omega, b, self.rng.choice(self.deltas, size=n)

    def _written(self, F: Formula) -> Formula:
        """How the encoder is shown F in training: as it is, or an equivalent wider rule."""
        most = self.config.rule_rewrites
        return widen(F, self.rng, most) if most else F

    # ----- acting -----

    def _collect(self) -> None:
        mdp, n = self.mdp, self.config.episodes_per_iteration
        F = self._written(self.formulas[self.rng.integers(len(self.formulas))])
        omega, b, delta = self._draw_specs(n)
        s = self.rng.choice(self.n_states, size=n, p=mdp.initial)
        prefix, alive = np.zeros((n, self.d)), np.arange(n)
        for t in range(mdp.horizon):
            slack = b[alive] - prefix[alive]
            with torch.no_grad():
                time = np.full(len(alive), t)
                embedding = self.encoder(F, self._tensor(slack))
                x = self._features(s[alive], slack, time, omega[alive], embedding, delta[alive])
                probs = torch.softmax(self.actor(x), dim=1).cpu().numpy().astype(float)
            eps = self.config.exploration
            probs = (1 - eps) * probs / probs.sum(1, keepdims=True) + eps / self.n_actions
            a = (probs.cumsum(1) < self.rng.random((len(alive), 1))).sum(1)
            a = np.minimum(a, self.n_actions - 1)
            table = mdp.prob[s[alive], a]
            k = (table.cumsum(1) < self.rng.random((len(alive), 1))).sum(1)
            k = np.minimum(k, table.shape[1] - 1)
            state = s[alive]
            r, s2 = mdp.reward[state, a, k], mdp.next_state[state, a, k]
            done = mdp.done[state, a, k] | (t + 1 == mdp.horizon)
            ints = np.column_stack([state, np.full(len(alive), t), a, s2])
            self.replay.add(ints, done, prefix[alive], r)
            prefix[alive] += mdp.gamma**t * r
            s[alive] = s2
            alive = alive[~done]
            if not len(alive):
                break

    # ----- learning -----

    def _update(self) -> None:
        cfg, mdp = self.config, self.mdp
        size = cfg.batch_size // cfg.formulas_per_batch
        critic_loss, parts = 0.0, []
        decoded = 0.0
        for _ in range(cfg.formulas_per_batch):
            F = self.formulas[self.rng.integers(len(self.formulas))]
            shown = self._written(F)
            index = self.rng.integers(self.replay.size, size=size)
            s, t, a, s2 = self.replay.ints[index].T
            done = self.replay.done[index]
            omega, b, delta = self._draw_specs(size)  # relabeled, independent of behavior
            slack = b - self.replay.prefix[index]
            reward = self.replay.reward[index]
            slack2 = slack - mdp.gamma ** t[:, None] * reward
            rows = torch.arange(size, device=cfg.device)
            actions = torch.as_tensor(a, device=cfg.device)

            x = self._features(s, slack, t, omega, self.encoder(shown, self._tensor(slack)), delta)
            predicted = self._predict(x, rows, actions)
            q = self.utility(x)[rows, actions]

            with torch.no_grad():
                encoder2, _, utility2 = self._target
                embedding2 = encoder2(shown, self._tensor(slack2))
                x2 = self._features(s2, slack2, t + 1, omega, embedding2, delta)
                pi2 = self._next_probs(F, s2, slack2, t + 1, omega, delta, x2)
                q2 = torch.einsum("ba,bad->bd", pi2, utility2(x2))
                ends = torch.as_tensor(done, device=cfg.device)[:, None]
                q_target = self._tensor(reward) + mdp.gamma * torch.where(ends, 0.0, q2)

            loss, term = self._critic_term(F, predicted, slack2, ends, x2, pi2, reward)
            critic_loss = critic_loss + loss + nn.functional.mse_loss(q, q_target)
            if term is not None:
                critic_loss = critic_loss + cfg.rule_loss * term
                decoded += float(term.detach())
            parts.append((F, shown, x.detach(), slack, t, omega, b, delta))

        self.stats["critic_loss"] = float(critic_loss.detach()) / cfg.formulas_per_batch
        if cfg.rule_loss:
            self.stats["rule_loss"] = decoded / cfg.formulas_per_batch
        self.critic_optimizer.zero_grad()
        (critic_loss / cfg.formulas_per_batch).backward()
        self.critic_optimizer.step()
        self._update_actor_and_multiplier(parts)
        with torch.no_grad():
            pairs = zip(self._target.parameters(), self._live.parameters(), strict=True)
            for target, live in pairs:
                target.lerp_(live, cfg.target_rate)

    def _next_probs(self, F, s2, slack2, t2, omega, delta, x2) -> torch.Tensor:
        """Policy at the next augmented states, whose critic features are `x2`."""
        return torch.softmax(self.actor(x2), dim=1)

    def _update_actor_and_multiplier(self, parts) -> None:
        actor_loss, multiplier_loss = 0.0, 0.0
        entropy, multiplier = 0.0, 0.0
        for F, shown, x, slack, t, omega, b, delta in parts:
            size = len(delta)
            with torch.no_grad():
                embedding0 = self.encoder(shown, self._tensor(b))
                context = torch.cat(
                    [self._tensor(omega), embedding0, self._tensor(delta)[:, None]], dim=1
                )
                gain = torch.einsum("bad,bd->ba", self.utility(x), self._tensor(omega))
                risk = self._risk(F, self._outputs(x, slack, t))
                # Initial states, for the multiplier target.
                s0 = self.rng.choice(self.n_states, size=size, p=self.mdp.initial)
                x0 = self._features(s0, b, np.zeros(size), omega, embedding0, delta)
                pi0 = torch.softmax(self.actor(x0), dim=1)
                m0 = self._outputs(x0, b, np.zeros(size))
                risk0 = self._risk(F, torch.einsum("ba,bam->bm", pi0, m0)).clamp(0, 1)
            g = self.multiplier.logit(context)
            lam = nn.functional.softplus(g)
            logits = self.actor(x)
            log_pi = torch.log_softmax(logits, dim=1)
            # Dividing by 1 + lambda keeps the step size stable when the multiplier is large.
            weight = lam.detach()[:, None]
            objective = (gain - weight * risk) / (1 + weight) - self._temperature * log_pi
            actor_loss = actor_loss - (log_pi.exp() * objective).sum(1).mean()
            entropy -= float((log_pi.detach().exp() * log_pi.detach()).sum(1).mean())
            multiplier += float(lam.detach().mean())
            actor_loss = actor_loss + self.config.logit_penalty * logits.pow(2).mean()
            # Step g directly by U - delta, as in the tabular version: going through the
            # softplus derivative would freeze lambda once g is very negative.
            low, high = self.config.multiplier_bounds
            excess = risk0 - self._tensor(delta)
            blocked = ((g.detach() <= low) & (excess < 0)) | ((g.detach() >= high) & (excess > 0))
            multiplier_loss = multiplier_loss - (g * excess.masked_fill(blocked, 0.0)).mean()
        self.stats["entropy"] = entropy / len(parts)
        self.stats["multiplier"] = multiplier / len(parts)
        self.actor_optimizer.zero_grad()
        (actor_loss / len(parts)).backward()
        self.actor_optimizer.step()
        self.multiplier_optimizer.zero_grad()
        (multiplier_loss / len(parts)).backward()
        self.multiplier_optimizer.step()

    def train(
        self,
        iterations: int,
        *,
        start: int = 0,
        every: int | None = None,
        checkpoint: Callable[[int], None] | None = None,
        observe: Callable[[dict[str, float]], None] | None = None,
    ) -> None:
        """Run steps `start` to `iterations`, decaying the rates linearly over the whole run.

        The temperature moves linearly to `final_temperature`, if one is set.

        `checkpoint(done)` is called after every `every` steps, except the last.
        `observe(stats)` is called after every step.
        """
        for i in range(start, iterations):
            fraction = 1 - (1 - self.config.final_rate_fraction) * i / iterations
            end = self.config.final_temperature
            if end is not None:
                first = self.config.temperature
                self._temperature = first + (end - first) * i / iterations
            for optimizer in (self.critic_optimizer, self.actor_optimizer):
                optimizer.param_groups[0]["lr"] = self.config.rate * fraction
            self._collect()
            self._update()
            if observe:
                observe(self.stats)
            done = i + 1
            if checkpoint and every and done % every == 0 and done < iterations:
                checkpoint(done)

    # ----- saving -----

    _MODULES = ("encoder", "moments", "utility", "actor", "multiplier")

    @property
    def gain(self) -> np.ndarray:
        """The gain-only preference."""
        return self._gain.copy()

    def state(self) -> dict:
        """Network weights only; see `training_state` for resuming."""
        return {name: getattr(self, name).state_dict() for name in self._MODULES}

    def load_state(self, state: dict) -> None:
        for name in self._MODULES:
            getattr(self, name).load_state_dict(state[name])

    _OPTIMIZERS = ("critic_optimizer", "actor_optimizer", "multiplier_optimizer")

    def training_state(self) -> dict:
        """Everything a later `train(..., start=)` needs to continue exactly."""
        replay = self.replay
        return {
            "networks": self.state(),
            "target": self._target.state_dict(),
            "optimizers": {n: getattr(self, n).state_dict() for n in self._OPTIMIZERS},
            "replay": {
                name: torch.from_numpy(getattr(replay, name)[: replay.size])
                for name in replay.ARRAYS
            },
            "replay_next": replay.next,
            "rng": self.rng.bit_generator.state,
        }

    def load_training_state(self, state: dict) -> None:
        self.load_state(state["networks"])
        self._target.load_state_dict(state["target"])
        for name in self._OPTIMIZERS:
            getattr(self, name).load_state_dict(state["optimizers"][name])
        replay = self.replay
        replay.size = len(state["replay"]["done"])
        replay.next = state["replay_next"]
        for name in replay.ARRAYS:
            getattr(replay, name)[: replay.size] = state["replay"][name].cpu().numpy()
        self.rng.bit_generator.state = state["rng"]

    # ----- queries -----

    def batch_policy(self, omega: np.ndarray, query: Query, greedy: bool = False) -> BatchPolicy:
        """Actor conditioned on one specification, for `exact_return_law`."""

        def policy(t: int, states: np.ndarray, slack: np.ndarray) -> np.ndarray:
            n = len(states)
            with torch.no_grad():
                tiled = np.tile(omega, (n, 1))
                embedding = self.encoder(query.F, self._tensor(slack))
                delta = np.full(n, query.delta)
                x = self._features(states, slack, np.full(n, t), tiled, embedding, delta)
                logits = self.actor(x)
                if greedy:
                    return np.eye(self.n_actions)[logits.argmax(1).cpu().numpy()]
                probs = torch.softmax(logits.double(), dim=1).cpu().numpy()
            return probs / probs.sum(1, keepdims=True)

        return policy

    def initial_moments(self, omega: np.ndarray, query: Query) -> np.ndarray:
        """Critic moments at the initial states under the current actor, heads averaged."""
        states = np.flatnonzero(self.mdp.initial > 0)
        n = len(states)
        slack = np.tile(np.asarray(query.b, dtype=float), (n, 1))
        probs = self.batch_policy(omega, query)(0, states, slack)
        with torch.no_grad():
            tiled, delta = np.tile(omega, (n, 1)), np.full(n, query.delta)
            embedding = self.encoder(query.F, self._tensor(slack))
            x = self._features(states, slack, np.zeros(n), tiled, embedding, delta)
            m = self._outputs(x, slack, np.zeros(n)).cpu().numpy()
        return np.einsum("s,sa,sam->m", self.mdp.initial[states], probs, m)

    def initial_risk(self, omega: np.ndarray, query: Query) -> float:
        """Critic estimate of P(F), or of its upper bound, at the initial states.

        Not a certificate.
        """
        moments = self.initial_moments(omega, query)
        if self._decodes(query.F):
            value = self._coefficients(query.F)[0].cpu().numpy() @ moments
        else:  # any order: solve the interval LP, widening it if the critic is inconsistent
            m_hat = dict(zip(self.basis, moments, strict=True))
            m_hat[frozenset()] = 1.0
            value = feasible_interval(query.F, self.basis, m_hat, self.d)[0].U
        return float(np.clip(value, 0, 1))
