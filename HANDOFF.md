# Handoff

State of the repository on 2026-12-26, for continuing on another machine. `README.md` is the
spec; this file records progress, decisions and open points. Read both.

## Status

| Milestone | State |
|---|---|
| M0 to M2 | Done, gates passed |
| M3 | In progress, **gate not passed** |
| M4, M5, M6 | Not started |

M3 has: neural ARBITER (finite MDPs only, fixed order-3 basis), direct query critic
(baseline 5), return bank (baseline 6), committed splits and probe set.

M3 still needs, in order:
1. LP intervals in the neural model for formulas above the basis order; several queries at once.
2. Baselines 2, 3 and 7 (and their `configs/method` files).
3. `eval/metrics.py`, `eval/stats.py` (seed intervals, hypervolume), `scripts/make_tables.py`.
4. Gate: risk MAE below 0.02 over all training specifications and seeds.
5. Decision point: report ARBITER against baselines 5 and 6, then stop and ask.

M4 then needs a data-collection path for sampled (Gymnasium) environments: the neural code
reads exact transition tables (`MDPArrays`). M5 needs that path plus continuous actions.

## Setup

Python 3.11. CPU:

    python3.11 -m venv .venv
    .venv/bin/pip install -r requirements.lock
    .venv/bin/pip install --no-deps --no-build-isolation -e .

GPU (Linux x86_64): the same, with `requirements-gpu.lock` in place of `requirements.lock`.
Set `NeuralConfig(device="cuda")`.

Check with `.venv/bin/pytest -q` (over 10 minutes on 4 CPU cores) and `.venv/bin/ruff check .`.

GPU support has not been run on a GPU. A test checks that no tensor is left on the default
device. Simulation, replay and exact evaluation stay on the CPU in NumPy, and the networks are
small, so measure whether the GPU helps before planning around it.

The paper builds with Tectonic 0.17.0 (kept in the git-ignored `.tools/` on the old machine).
CI (`.github/workflows/ci.yml`) has never run: the repository has no remote.

## Running experiments

    python scripts/train.py env=corr_mdp method=arbiter_anchored seed=0 config.device=cuda
    python scripts/build_library.py --run results/<run_id> --episodes 10000 --order 3 --zeta 0.05
    python scripts/evaluate.py --run results/<run_id> --phase val

Methods: `arbiter_anchored`, `query_critic`. The return bank is evaluated on the same episodes
as each run. Training has no checkpoints: an interrupted run starts again.

## Decisions by the user

- `variables(F)` means essential variables.
- M2 gate: exact moments match README 8.3; sampled runs stay below the optimum and approach it.
- `CorrMDP-v0` has two dependence parameters, `rho` and `kappa`; experiments use 0.5 and 0.5.
- Multiplier: `lambda = softplus(g(...))` as in the README. The paper text says projected ascent
  and needs updating by the user.
- `certify` accepts several queries; the training LP doubles `eta` until feasible and logs it.
- A 5-task `CorrMDP` variant gives orders 4 and 5.
- Order 3: train has `x AND (y OR z)`; validation `x OR (y AND z)` and OR3; test AND3 and MAJ3.
- CorrMDP thresholds: train on 0.5 and 2.5, hold 1.5 out for validation and test.
- A separate order-5 probe set is used only for the M3 report.
- M3 uses the fixed order-3 basis; adaptation is M4. Gate MAE is taken at initial states.
- **Training preferences are half gain-only, half Dirichlet(1)** (departs from README 5.1).
  All learned baselines must use the same sampler (`algo/preferences.py`).
- M5 stays in scope and will be continued on a GPU machine.
- **Baseline 1 (KR-IQN): run the authors' code unchanged in a separate process, outside this
  repository, behind our own adapter.** Do not copy or port it (it states no license).
- Return bank radius: union over all monotone formulas at every grid threshold (reads no split).
- The user makes all commits.

## Implementation choices that differ from or add to the spec

- The actor objective is divided by `1 + lambda`, large logits are penalized, rates decay.
- `g` is stepped directly by `U - delta`, within bounds.
- The utility critic has no entropy term. The tabular version has one critic table, no ensemble.
- Networks see slacks only for objectives that training formulas use.
- Extra modules: `envs/finite_mdp.py`, `algo/neural.py`, `algo/preferences.py`.

## Open points

- **Strict limits are not reliably obeyed.** On ParityBandit at `delta = 0` the actor keeps about
  40% on risky actions after 12,000 iterations although lambda is at its cap. Cause unknown; the
  test is marked as a known failure. Untested guess: the actor barely distinguishes `delta`.
- Direct mode: the README does not say whether the actor acts greedily or by sampling.
- CorrMDP thresholds are placeholders, not reference-policy quantiles.
- Clopper-Pearson (optional in the README) gives asymmetric radii; the LP takes a symmetric `eta`.

## Diagnostics so far (not results; never put them in the paper)

One seed, 5-task CorrMDP, training split, 20,000 iterations, `Dirichlet(1)` preferences only:
risk MAE 0.23 at gain-only preferences (10 queries), 0.016 at random preferences (40 queries);
14 of the 40 policies exceeded their limit. About 0.15 to 0.2 s per iteration on 4 CPU cores.
With the half gain-only sampling (same setup, 40 training specifications, half gain-only): risk
MAE 0.033 (gain-only 0.037, Dirichlet 0.029; gate 0.02); 18 of 40 policies exceed their limit,
by 0.14 on average and 0.34 at most. The run took 55 minutes, two evaluations included.

Scaling the `delta` input by 10 (tried, then removed) helped on ParityBandit but not on
CorrMDP: MAE 0.036, 19 of 40 limits broken. On the 19 broken policies lambda is large (median
90, range 17 to 193; `multiplier_bounds` does not bound the network output) and the critic also
reports 18 of them as broken. So the actor is not acting on a signal it has. Next idea, untested:
constrained samples get small gradients beside unconstrained ones (returns up to about 8, risks
at most 1); try a cross-entropy actor loss toward `softmax(objective / temperature)`.

The cross-entropy actor update was then tried on ParityBandit (two seeds, 6,000 iterations) and
is **worse**: at `delta = 0` it picks the risky `odd` action with probability 0.82 to 0.99. The
cause was not investigated. Source is unchanged. Do not retry it without diagnosing first.

Certified mode, same checkpoint as the half gain-only run (one seed, 32 library policies from
training specifications, N = 10,000, radius 0.0256, grid {0.5, 1.5, 2.5}, 24 validation
queries): 17 refused, 0 true violations. With exact moments and no radius, 12 were refused; all
12 queries that an always-protect policy satisfies were then certified, against 7 with the
radius. The optimum is not computed, so the gain lost to weak library policies is unknown.

## Before leaving this machine

- Commit everything, including `CLAUDE.md` if the next machine should have the project rules.
- Copy the repository or add a **private** remote: a public one could break paper anonymity.
- Claude Code memory and temporary files do not travel; this file is the record.
