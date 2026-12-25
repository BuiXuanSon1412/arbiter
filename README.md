# ARBITER: Adaptive Risk Basis with Intervals

Implementation specification for Claude Code. The companion paper is `paper/` (`main.tex`, shared text in `paper/sections/`).

**Goal.** Build a reproducible research codebase for zero-shot multi-objective RL under compositional joint-risk constraints: train on simple failure events, deploy under unseen logical combinations of them, and refuse when the learned statistics cannot certify a policy.

**Status.** No experiment has been run. The paper's result tables are placeholders.

---

## 0. Rules for the coding agent

1. **Never invent results.** Every number in `paper/tables/` comes from `scripts/make_tables.py` reading files in `results/`. Missing runs stay `--`.
2. **Work by milestone (section 9).** Do not start one until the previous gate passes. Report the gate output each time.
3. **Tests first for the math core** (`arbiter/logic`, `arbiter/risk`). Section 8 lists required exact values.
4. **Never read test queries during training, tuning, basis selection or calibration.** The loader must raise unless `--phase test` is set.
5. **Do not call an estimate certified** unless it comes from the procedure in section 5.3. Critic-based values are named `*_estimate`.
6. **Report negative results as they are.** If a baseline wins, the table says so. Do not change the protocol after seeing test results.
7. **Ask before** any run over 2 GPU-hours, any change to the query splits, or any deviation from the definitions in section 1.
8. All code, comments, logs and reports are in English.
9. **Method name in the paper.** Generated tables and text write the method with the LaTeX macro `\method` (defined in `paper/sections/macros.tex`), never as a literal string. The package, config and CLI name is `arbiter`.

---

## 1. Problem definition

- MO-MDP with finite horizon `T`, reward vector `r_t` in R^d, discount `0 < gamma <= 1`.
- Return `Z = sum_{t=0}^{T-1} gamma^t r_t`.
- **Failure event** `E_i = {Z_i <= b_i}`. Bits `e_i = 1` mean failure.
- **Query** `q = (F, b, delta)`: `F` is a monotone formula (AND, OR, k-of-n) with `F(0) = 0`.
- **Objective:** maximize `E[omega^T Z]` subject to `P(F(e) = 1) <= delta`, for one or more queries.

### Budget augmentation

`b_0 = b`, `b_{t+1} = (b_t - r_t) / gamma`. Then `Z_i <= b_i` if and only if `b_{T,i} >= 0`.

Numerics: `b_t` grows like `gamma^-t`. Store and feed the network the slack `c_t = gamma^t * b_t`, with `c_{t+1} = c_t - gamma^t * r_t`, plus `t / T`. Same sign test at the end: `c_{T,i} >= 0`.

Augmented state: `x_t = (s_t, c_t, t/T, omega, embed(F), delta)`. With several queries, keep one slack vector per query.

Time-limit truncation at `T` is a true terminal here, since the horizon is part of the problem. Early termination of the environment is also terminal: later rewards are zero.

---

## 2. Method in brief

For a subset `S` of objectives, `phi_S(e) = prod_{i in S} e_i` and `m_S(x,a) = P(all events in S fail | x,a)`.

| Fact | Formula | Consequence in code |
|---|---|---|
| Exact closure | `m_S(x,a) = E[m_S(x',a')]`; terminal `prod_{i in S} 1{c_{T,i} >= 0}` | Bootstrap with **no discount** and no mixing between subsets |
| Exact decoding | `P(F) = sum_S alpha_S(F) m_S` | Compute `alpha` analytically; **do not** train a decoder |
| Identification | exact if and only if `supp(alpha(F))` is inside the basis | Data-free sufficiency test |
| Ambiguity | worst case is `2 * min_c max_e abs(F(e) - sum_S c_S phi_S(e))` | One small LP |
| Interval | LP over laws on `{0,1}^d` with moments within `eta_S` | `L(F)`, `U(F)` |

`alpha_S(F) = sum_{R subset of S} (-1)^(|S|-|R|) F(1_R)`.

### Two variants

- **Anchored (main).** Critic input includes the slack. Closure error is zero by construction.
- **Unanchored (ablation).** Fixed smooth features `f_k(z)` of the return to go, a learned matrix `A(r)` with `f(r + gamma z) ~ A(r) f(z)`, targets `A(r) m_target(x',a')`, terminal `f(0)`. Constrain the row L1 norm of `A`. Closure loss applies **only here**.

### Two deployment modes

- **Certified:** choose a mixture over a frozen policy library using section 5.3, or refuse.
- **Direct:** condition the actor on the unseen formula. The critic's `U` is an uncertified estimate.

Report the modes separately everywhere.

---

## 3. Repository layout

```
arbiter/
  logic/      formula.py  canonical.py  mobius.py  splits.py
  risk/       features.py  interval_lp.py  ambiguity.py  certificate.py
  envs/       parity.py  corr_mdp.py  resource.py  dst.py  mujoco.py  wrappers.py
  models/     spec_encoder.py  moment_critic.py  utility_critic.py  actor.py  closure.py
  algo/       arbiter.py  basis.py  dual.py  replay.py  library.py
  baselines/  joint_mmd.py  marginal_iqn.py  query_critic.py  return_bank.py
              capql_pd.py  kr_iqn_adapter.py  fixed_basis.py  oracle.py
  eval/       rollout.py  metrics.py  stats.py
configs/      env/  method/  experiment/
scripts/      make_splits.py  train.py  build_library.py  evaluate.py  make_tables.py
tests/
results/      one folder per run: config.yaml, metrics.parquet, git_sha.txt, env.txt
paper/        LaTeX sources
```

Stack: Python 3.11, PyTorch, Gymnasium, MO-Gymnasium, NumPy, SciPy (HiGHS), Hydra or plain YAML, pytest. Pin exact versions in a lock file at M0. Typed public functions, `ruff` clean.

---

## 4. Math core: interfaces

```python
# arbiter/logic
class Formula:                       # immutable tree: Atom(i), And(...), Or(...), KofN(k, ...)
    def evaluate(self, e): ...       # e: (..., d) in {0,1}; returns (...,)
    def variables(self) -> frozenset[int]: ...

def truth_table(F, d) -> np.ndarray             # length 2**d
def canonical_key(F) -> str                     # over variables(F) only; min over permutations
def mobius(F, d) -> dict[frozenset[int], int]   # nonzero coefficients only

# arbiter/risk
def interval(F, basis, m_hat, eta, d) -> IntervalResult   # L, U, dual_upper, law_upper, law_lower, status
def worst_case_ambiguity(F, basis, d) -> float            # in [0, 1]
def certify(bank_moments, eta, F, b, delta, utilities) -> Deployment   # mixture weights or refusal
```

Details:

- The LP needs the empty set in the basis (`m = 1`, `eta = 0`). Use HiGHS through `scipy.optimize.linprog`.
- `dual_upper` is `dU/dm_hat`. Check its sign against finite differences.
- For `d > 12`, keep only `variables(F)` and drop constraints on other objectives. This is still conservative. If `|variables(F)| > 14`, use column generation, and never return a value from a run that did not finish as an upper bound.
- If the LP is infeasible, the moments are inconsistent. For certification, return **refuse**. For training, increase `eta` until feasible and log the event.
- `canonical_key` by brute force is fine up to 8 variables. Beyond that, use symmetry classes of variables first.

---

## 5. Algorithm

### 5.1 Training loop

1. Start with `basis = {empty} + singletons`.
2. Sample `omega ~ Dirichlet(1)` and a query from the training split. Roll out the actor on the augmented state. Store `(s, a, r, s', t, done)` and full episode returns.
3. Sample a batch. **Relabel** `b`, `omega` and `F` independently of the behavior policy (dynamics do not depend on them) and recompute `c`, `c'`. Draw `c_t` as `b_0 - sum_{k<t} gamma^k r_k` for a sampled `b_0`, so that relabeled slacks are reachable.
4. **Moment critic:** sigmoid head per subset; binary cross-entropy to the soft target `m_target(x', a')`, `a' ~ actor(x')`; exact terminal value. Use an ensemble of at least 2 heads for a spread estimate. Taking the maximum over heads is conservative only for monotone decoding, so average heads for targets.
5. **Utility critic:** vector-valued soft critic, discounted by `gamma`, conditioned on `x`.
6. **Actor:** maximize `omega^T Q(x,a) - sum_j lambda_j * sum_S y_S^(j) m_S(x,a) + entropy`. Here `y^(j)` is `alpha(F_j)` if the basis is sufficient, otherwise the LP dual held fixed. Reparameterized gradient for continuous actions, exact expectation for discrete ones.
7. **Multipliers:** `lambda = softplus(g(omega, embed(F), delta))`, updated on initial states with target `U_estimate - delta`.
8. Every `H` updates, run basis adaptation.

Suggested starting values (tune on validation only): Adam `3e-4`, batch 256, target rate `0.005`, two hidden layers of 256, replay `1e6`, multiplier rate `1e-4`, `H = 10_000`.

### 5.2 Basis adaptation

Criterion: `J(B) = max_{F in val} width_B(F) + lambda_c * closure_error + beta * |B|`. The closure term is 0 for the anchored variant.

- **Expand:** take the widest validation formulas. Candidates are `supp(alpha(F)) \ B`. Score each by `|law_upper(phi_S) - law_lower(phi_S)|` averaged over calibration states. Add the top few up to `K_max`.
- New heads copy the trunk and are fitted on replay before use in the actor.
- **Prune:** remove a subset if the largest validation width rises by less than `tau_prune`. Never prune singletons or the empty set.
- Log every change with the reason and the width before and after.

### 5.3 Certified deployment

1. Freeze parameters. Build `M` policies by fixing training specifications `(omega, F, b, delta)`.
2. Run `N` **fresh** episodes per policy with seeds never used before. Store the return vectors.
3. On a threshold grid `G`, compute empirical moments for all `|S| <= r`.
4. Radius `eta = sqrt(log(2 * M * Gamma / zeta) / (2N))`, with `Gamma = sum_{k=1..r} C(d,k) |G|^k`.
5. For a new query, round `b` **up** to the grid. If `b_i` is above the grid, set `e_i = 1`.
6. Compute `U_j` for each policy. Solve `max_w sum w_j u_j` subject to `sum w_j U_j <= delta`, `w` in the simplex. Refuse if infeasible.
7. Draw `j ~ w` once per episode.

Optional: replace Hoeffding by Clopper-Pearson with the same union count. Report both.

The certificate covers these policies and this evaluation distribution. It does **not** cover direct mode or changed dynamics.

---

## 6. Environments

| Id | Spec | Ground truth |
|---|---|---|
| `ParityBandit-v0` | One step, d = 4. Failure bits on objectives 1 to 3, gain on objective 4. See section 8.3 | Exact |
| `CorrMDP-v0` | Tabular, `T <= 6`, finite rewards. A dependence parameter changes the joint law with marginals fixed | Exact by enumeration; optimum by an occupancy LP on `(s, b, t)` |
| `ResourceAlloc-v0` | d in {5, 10, 20}, shared budget, latent-factor shocks (Gaussian copula). Return is service level per resource | Monte Carlo |
| `StochasticDST-v0` | MO-Gymnasium Deep Sea Treasure with action noise | Monte Carlo |
| `NoisyMO-{Hopper,HalfCheetah,Ant}` | MO-Gymnasium MuJoCo with random pushes and actuator noise | Monte Carlo |

Hopper, HalfCheetah and Ant have few reward components, so high-order formulas are impossible with the default rewards. Either expose more components (velocity, energy, height, tilt, contact) and document them, or restrict these tasks to low `d`. Use `CorrMDP` and `ResourceAlloc` for high-order claims.

Set thresholds from quantiles of a reference policy, on separate episodes, so that queries range from feasible to infeasible.

---

## 7. Protocol

### 7.1 Splits

- Split by `canonical_key`, so no test formula is a relabeling of a training formula. Write `splits/*.json` with a SHA-256, commit it before training, and check it at load.
- **Train:** single and pairwise events, a few shallow formulas.
- **Validation:** different shallow formulas and some of order 3.
- **Test:** order 3 and above, unseen topologies, new thresholds, 2 to 3 simultaneous queries.
- **Dependence shift** (changed copula, same queries) is a separate experiment. Never pool it with query shift.

### 7.2 Baselines

All get the same specification, environment steps, network size and tuning budget.

1. **KR-IQN + Monte Carlo.** Authors' code: `https://github.com/GwangPyo/risk_morl` (JAX/Flax; its README states no license). Do not copy it into this repository. Run it in a separate process through an adapter, or reimplement from the paper. Ask the user first.
2. **Joint return critic (MMD) + conditioned actor.**
3. **Marginal IQN**, with independence and with Frechet bounds.
4. **CAPQL + primal-dual.** Start from MORL-Baselines.
5. **Direct query critic:** predicts `P(F | x, a)` from the formula embedding. Same closure property, no guarantee on unseen `F`.
6. **Return bank:** stores the raw returns of the library in section 5.3 and evaluates `F` on them directly.
7. **Fixed bases** `B_1`, `B_2`, `B_3`, and a random basis of equal size.
8. **Per-query retraining** as a reference.

**Baselines 5 and 6 decide whether the paper stands.** For a fixed initial-state distribution, the return bank answers any formula with no basis at all. ARBITER must win on state-dependent acting, memory, or conditioning on many initial states. Implement both early (M3).

### 7.3 Metrics

Utility; feasible hypervolume (reference point fixed in the config); true failure probability; excess risk `max(0, p - delta)`; satisfaction rate; refusal rate **split by true feasibility**; risk MAE; interval coverage and width; `|B|`; training time; peak memory; inference latency at batch size 1.

- At least 5 seeds. Report the mean and a 95% interval across seeds.
- At least 10,000 evaluation episodes per policy and query when `delta <= 0.05`, with exact binomial intervals.
- Always print satisfaction next to refusal. A method that refuses everything satisfies every constraint.

### 7.4 Ablations

Fixed or adaptive basis at equal `|B|`; no expansion; no pruning; point estimate or `U`; anchored or unanchored; unanchored without closure loss; train on low order and test on high order.

"No closure loss" is meaningful only for the unanchored variant.

---

## 8. Required tests with exact values

### 8.1 Decoder

| F (0-indexed) | Nonzero coefficients |
|---|---|
| 2-of-{0,1,2} | {01}: 1, {02}: 1, {12}: 1, {012}: -2 |
| OR(0,1,2) | singles: 1, pairs: -1, {012}: 1 |
| (0 AND 1) OR (2 AND 3) | {01}: 1, {23}: 1, {0123}: -1 |
| 0 AND (1 OR 2) | {01}: 1, {02}: 1, {012}: -1 |

Property test: for random formulas, `sum_S alpha_S phi_S(e) == F(e)` on all `2**d` points.

### 8.2 Worst-case ambiguity

Basis = all subsets of size at most `r`. MAJ is `(floor(d/2)+1)`-of-`d`. Tolerance `5e-4`.

| F | d | r=1 | r=2 | r=3 | r=4 |
|---|---|---|---|---|---|
| AND (OR is equal) | 3 | 0.6667 | 0.2500 | 0 | |
| AND | 5 | 0.8000 | 0.4444 | 0.2000 | 0.0625 |
| AND | 10 | 0.9000 | 0.6667 | 0.4286 | 0.2424 |
| AND | 20 | 0.9500 | 0.8182 | 0.6477 | 0.4782 |
| MAJ | 3 | 0.5000 | 0.5000 | 0 | |
| MAJ | 5 | 0.6667 | 0.6667 | 0.3750 | 0.3750 |
| MAJ | 10 | 0.8333 | 0.8148 | 0.6333 | 0.5924 |
| MAJ | 20 | 0.9091 | 0.9043 | 0.7843 | 0.7734 |

For symmetric `F` and a full order-`r` basis, reduce to polynomials of degree `r` in the number of failures. For `d <= 5`, also check the reduction against the full cube, and check primal against dual.

### 8.3 ParityBandit

Actions: `even` (bits uniform over {000, 011, 101, 110}, gain 0.5), `odd` (uniform over {111, 100, 010, 001}, gain 1.0), `safe` (no failure, gain 0). Reward on objectives 1 to 3 is `1 - bit`, threshold 0.5. Query: AND of the three failures. Utility is the gain.

- `even` and `odd`: all singles 1/2, all pairs 1/4; true triple 0 and 1/4.
- With pairwise moments the interval is `[0, 0.25]` for both. With singles only it is `[0, 0.5]`.

Best certified value with exact moments:

| Basis | delta | Mixture | Single policy |
|---|---|---|---|
| order 2 | 0.05 | 0.2 | 0 |
| order 2 | 0.10 | 0.4 | 0 |
| order 2 | 0.25 | 1.0 | 1.0 |
| order 3 | 0.05 | 0.6 | 0.5 |
| order 3 | 0.10 | 0.7 | 0.5 |
| order 3 | 0.25 | 1.0 | 1.0 |

### 8.4 Dynamics and certificates

- **Closure:** random tabular MO-MDP with `gamma = 0.9`, `T = 4`, `d = 3` and a policy that depends on the budget. The moment recursion equals full enumeration within `1e-10` for every subset.
- **Slack:** the `c_t` and `b_t` recursions agree on the terminal sign test. Test `gamma = 1` and `gamma < 1`, and exact ties `Z_i = b_i` (a tie is a failure).
- **Interval validity:** random laws, moments estimated from samples, radius from section 5.3. Joint coverage over all test formulas is at least `1 - zeta`.
- **Dual gradient** matches finite differences where the LP solution is unique.
- **Radius:** `d=5, r=3, |G|=5, M=32, zeta=0.05` gives 0.0269 at `N=10_000` and 0.0085 at `N=100_000`.
- **Leakage:** loading test queries outside the test phase raises.

---

## 9. Milestones and gates

| M | Deliverable | Gate |
|---|---|---|
| M0 | Repository, lock file, CI, empty tables compile in the paper | `pytest` runs, paper builds |
| M1 | `logic`, `risk` | All tests in 8.1 to 8.3 pass |
| M2 | Exact environments, tabular ARBITER, certified mode | 8.4 passes; exact optimum reached on ParityBandit |
| M3 | Neural ARBITER on exact environments; baselines 2, 3, 5, 6, 7 | Critic risk MAE below 0.02 on training formulas. **Decision point:** report ARBITER against baselines 5 and 6, then stop and ask the user |
| M4 | ResourceAlloc and DST, basis adaptation, ablations | 5 seeds complete, splits hash unchanged |
| M5 | MuJoCo tasks; baselines 1, 4, 8 | Budgets equal across methods in the run log |
| M6 | One test-set run, tables, figures | `make_tables.py` fills all cells it has data for; no manual edits |

ICML 2027 dates (all AoE): abstract 14 January 2027, full paper 22 January 2027. If time is short, finish M0 to M4 properly and drop M5.

---

## 10. Commands

```bash
python scripts/make_splits.py   --config configs/experiment/main.yaml
python scripts/train.py         env=corr_mdp method=arbiter_anchored seed=0
python scripts/build_library.py --run results/<run_id> --episodes 10000 --order 3 --zeta 0.05
python scripts/evaluate.py      --run results/<run_id> --phase val
python scripts/evaluate.py      --run results/<run_id> --phase test   # once, at M6
python scripts/make_tables.py   --results results/ --out paper/tables/
```

`make_tables.py` overwrites `tab_synthetic.tex`, `tab_main.tex` and `tab_ablation.tex`. It keeps the labels `tab:synthetic`, `tab:main` and `tab:ablation`, removes the `\pending` marker only when a table is complete, and writes the run ids used in a comment at the top of each file.

---

## 11. Risks to check early

1. **Direct query critic is as good as ARBITER.** Then the contribution rests on certification and refusal, not on prediction.
2. **Return bank dominates.** Then add settings with many initial states, or narrow the claim.
3. **Intervals too wide.** Order-limited bases are weak for large `d` (section 8.2). Select subsets, do not raise the order.
4. **Large coefficients amplify moment error.** For a `d`-way OR, `sum |alpha_S| = 2^d - 1`. Consider an equivalent basis on `1 - e_i` for OR-heavy formulas and test it.
5. **Rare events.** At `delta = 0.01` the Hoeffding radius at `N = 10_000` already exceeds the limit. Use Clopper-Pearson and more episodes.
6. **Error over long horizons.** The recursion is undiscounted. Compare one-step targets with Monte Carlo and multi-step targets.
