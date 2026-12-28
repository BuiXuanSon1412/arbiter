# M3 diagnosis, part 1: certificate margins and critic error

Task A and task B1. No training was run. Validation and probe queries only; the test split,
the splits, the 0.02 gate and `paper/` are unchanged. Numbers are from `tables.md`
(`scripts/m3_report.py`), built from `certificates_s*.parquet`, `constants_s*.csv`,
`critic_*.parquet`. CorrMDP with 5 tasks, 5 seeds, ± is a 95% t interval across seeds.

## Result

**ARBITER does not beat the return bank under any fair margin tried.** On every margin type, on
both query sets, it refuses as many queries or more, and on queries both accept its value is
equal or lower.

- With the full basis and a margin that treats the rule as one number, ARBITER is identical to
  the bank (same refusals, same value): it is the same estimate.
- With the order-3 basis, or with margins added up moment by moment, it is worse.

## Task A

### Margin types frozen on validation, shown on the probe set

Certified margins (finite-sample):

| method | margin type | mean margin | refused | unnecessary refusals |
|---|---|---|---|---|
| bank | Clopper-Pearson | 0.017 | 0.175 | 0.013 |
| ARBITER, order 3 | one number, Clopper-Pearson | 0.057 | 0.227 | 0.065 |
| ARBITER, full basis | one number, Clopper-Pearson | 0.017 | 0.175 | 0.013 |

Calibrated margins (`*_calibrated`, not certified):

| method | margin type | mean margin | refused | unnecessary refusals |
|---|---|---|---|---|
| bank | studentized bootstrap, all monotone rules | 0.013 | 0.170 | 0.008 |
| ARBITER, order 3 | studentized bootstrap, all monotone rules | 0.046 | 0.206 | 0.044 |
| ARBITER, full basis | studentized bootstrap, all monotone rules | 0.013 | 0.170 | 0.008 |

- 16.2% of probe queries are infeasible for every policy. The rest of the refusals are
  unnecessary. The stored library can meet every query that any policy can, on both sets,
  so both definitions of feasibility give the same split.
- No margin type had a violation. The no-margin floor violated in 30% of validation queries
  (all methods) and 30% to 47% of probe queries, **above zeta = 0.05**, so a margin is needed.
- The floor refuses 0.149 to 0.150 on the probe set.
- The union bound covers 1,841,697 (rule, threshold) pairs per policy for the bank, 375 moment
  events for order 3 and 1,023 for the full basis, times 32 policies.

### What changed since the earlier comparison

- A better margin helps both. On the probe set, Clopper-Pearson lowers the bank's refusals from
  0.225 to 0.175, and ARBITER order 3 from 0.472 to 0.205 (added up per moment).
- So most of ARBITER's earlier gap came from how its margins were added. None of it turns into
  an advantage.
- ARBITER's upper bound is sometimes below the bank's for a given query and policy (up to 11% of
  pairs on validation, Clopper-Pearson per moment). It still refuses more overall.

### Limits of this comparison

- Validation has 24 queries, half infeasible, and many margin types tie there. The frozen choice
  rests on the tie-break (smaller mean margin). For ARBITER order 3, adding up Clopper-Pearson
  margins does better on the probe set (0.205) than the frozen type (0.227). The choice was not
  changed after seeing this.
- "One number" applies only when the basis holds the whole rule. Other queries fall back to
  moment margins under a larger union bound.
- "Tighter" compares upper bounds only.
- 5 libraries from one small environment. Zero violations here is not proof of coverage.

## Task B1: where the critic error is

Error over visited states, not only initial states (the gate measures initial states: 0.027 for
ARBITER, 0.016 for the query critic). The two methods are measured on their own states and their
own replay data, so this does not attribute the gap. B2 is for that.

- **About twice the query critic's error in most groups:** 0.018 to 0.024 against 0.010 to 0.012
  by number of variables, on every seed.
- **Grows with steps to go:** rule error 0.015 to 0.028 (query critic 0.005 to 0.016).
- **Largest at middle probabilities:** 0.052 for true risk in [0.2, 0.8) (query critic 0.028).
  Rare risks have large relative error: 0.44 for [0.01, 0.05) (query critic 0.30).
- **Rules already certain to fail:** 0.072 against 0.001. These are 1.9% of the weight, so a
  small part of the average. A possible cause, **not tested**: once one event is settled, the
  network does not force the related moments to agree.
- **Single moments are the least accurate:** 0.015 for |S| = 1, 0.006 for 2, 0.003 for 3.
  Relative to their size, higher-order moments are worse (0.12, 0.20, 0.31).
- **Gain-only preferences are harder** than mixed ones for both methods.

## d = 8 and d = 12: what is needed (not run)

The environment accepts any number of tasks. Needed:

1. **A pre-declared rule class**, since all monotone rules cannot be counted at d = 12. Sizes and
   margins for "monotone rules on at most k = 3 or 4 events" are in the last table of
   `tables.md`.
2. **New query splits** for d = 8 and 12 from that class. This needs your approval (rule 7).
3. **New libraries:** train the networks at each d, then record 32 policies x 10,000 episodes.
4. **Monte Carlo ground truth** for the violation check: exact laws are out of reach at d = 12.
5. **Compute:** at d = 5 one training run took about 45 to 55 minutes here. Five seeds at two
   sizes is then about 7 to 10 hours for ARBITER alone **if the cost did not grow with d**. It will
   grow (26 moments now; 93 and 299 at order 3), by an amount I have not measured. A timing run
   of a few hundred iterations would settle it.

Expectation, not a result: a single moment's margin (0.027 to 0.030) is only a little below the
bank's (0.029 to 0.034), and most rules add several, so the bank should still do at least as well
inside such a class.

---

# M3 diagnosis, part 2: tasks B2, B3 and B4

Run on 2026-12-28 on a Windows machine (RTX 5070, 28 cores). Training queries only. The test
split, the other splits, the 0.02 gate and `paper/` are unchanged. Tables below are copied in
by `scripts/embed_report_tables.py` from files that scripts wrote; each block names its file.
Files: `b2/` (task B2), `b3_tables.md` and `b3/` (task B3), `b4_reference.md` (task B4).

## Result

**The moment critic is not better than the direct query critic, and under identical policy and
data it is worse.** Nothing measured in B2 favors it.

- At initial states (the gate's quantity) it is 0.0029 worse, ±0.0029 over 3 seeds (the interval
  just reaches zero, so the gap is small and not clearly nonzero). The sign is the same in all
  3 seeds.
- Over all states the policy visits, it is worse in every seed: rule MAE 0.0214 to 0.0227
  against 0.0145 to 0.0157.
- **Neither critic passes the 0.02 gate under B2's conditions** (query critic 0.0227 to 0.0247
  at initial states). Closing the gap to the query critic would not by itself pass the gate.
- The extra error is not horizon accumulation. It is largest with one step to go, where the
  target is the exact terminal value (0.0167 against 0.0065), and shrinks to 0.0264 against
  0.0234 at four steps.
- The only place the moment critic looked better is the order-5 probe set in the earlier
  runs (0.1015 against 0.2065), with intervals that overlap heavily (`b4_reference.md`). That
  comparison used each method's own policy, and I did not test the difference.

## Setup and what changed in the repository

- **Environment.** Python 3.11.9 in `.venv` (the one you created), torch 2.16.0+cu132 (same
  version as `requirements.lock`, CUDA build), the other packages at the versions of
  `requirements.lock`. `environment_check.txt`: CUDA visible, a kernel ran, `pip check` clean,
  `ruff` clean. Tests: 310 passed and 1 expected failure (`test_actor_respects_a_strict_limit`,
  already marked xfail in the handoff), 311 collected, run in parallel groups.
- **Lock hashes were not enforced.** `requirements.lock` was compiled on Linux and lacks the
  Windows wheel hashes (`markupsafe` failed the check), so I installed the pinned versions
  without hash checking. Versions are unchanged.
- **Splits.** The first test run failed on `SHA-256 mismatch for split 'train'`: git had
  checked the split files out with CRLF line endings. The committed bytes match the `.sha256`
  files for all four splits. I rewrote the eight split files to the committed bytes (checked
  first: identical apart from carriage returns) and added `splits/* -text` to the local
  `.git/info/attributes` so git does not convert them again. `git diff` shows no content change
  in `splits/`.
- **Code.** One edit outside the new scripts: `arbiter/eval/runs.py` imported the Unix-only
  `resource` module at the top, which fails on Windows. The import is now inside a helper that
  returns NaN where it is missing; it feeds only the `peak_memory_mb` field. New scripts:
  `scripts/b3_checks.py`, `scripts/b4_reference.py`, `scripts/embed_report_tables.py`.
- **Not committed**; you make all commits.

## Task B2: both critics, one policy, one dataset

`scripts/shared_data_critics.py`: the actor of the seed-0 ARBITER run is frozen, one dataset of
1,000,000 transitions is collected with it (`b2/config.yaml` has all settings), and both critics
train for 20,000 iterations on identical minibatches, then are measured on the same augmented
states of the 165 training specifications of the gate check.

**Device.** CPU is faster (`b2/benchmark.txt`): 0.0606 s per iteration (moment) and 0.0568 s
(query) on CPU against 0.1238 and 0.1230 on CUDA, with the projection 2.8 hours against 5.0 for
three seeds. These networks are tiny, so the GPU waits on kernel launches. Caveat: the GPU was
also in use by other programs (about 39% busy) and two CPU cores by a Docker container, so the
absolute times are not clean. The run used the CPU.

**Time.** 11,086 s of the 18,000 s limit (`b2/seconds.json`). The script said the gap is not
clear, but **I did not add seeds 3 and 4**, because the 6,914 s left do not cover both. Each
critic took about 1,400 s to train (8,389 s for the 6 critics, read from `seconds.json` when
evaluation began; the evaluation of those 6 took 2,684 s). Two more seeds are 4 critics, about
5,600 s of training plus about 4,500 s of evaluation (2,684 s scaled to 10 critics), which is
over the limit. A single extra seed would be about 2,800 s plus 3,600 s, inside the limit by
about 500 s, but the script keeps its own evaluation reserve and would stop partway, and you
asked for both seeds or none. Say if you want a higher limit or one extra seed.

<!-- embed b2/b2_tables.md :: Risk MAE at initial states (the gate's quantity, under the frozen policy) | Rule risk by number of variables | Rule risk by steps to go | Rule risk by true probability -->
### Risk MAE at initial states (the gate's quantity, under the frozen policy)

| seed | arbiter_anchored | query_critic | difference |
|---|---|---|---|
| 0 | 0.0268 | 0.0228 | 0.0040 |
| 1 | 0.0264 | 0.0247 | 0.0017 |
| 2 | 0.0257 | 0.0227 | 0.0030 |

Mean difference (moment minus query critic): 0.0029 ±0.0029. The 95% interval does not exclude zero over 3 seeds.

#### Rule risk by number of variables

| size | method | MAE | signed error | relative | share of weight |
|---|---|---|---|---|---|
| 1 | arbiter_anchored | 0.0188 ±0.0093 | 0.0121 ±0.0142 | 0.156 ±0.077 | 0.091 |
| 1 | query_critic | 0.0090 ±0.0032 | 0.0055 ±0.0049 | 0.075 ±0.026 | 0.091 |
| 2 | arbiter_anchored | 0.0235 ±0.0014 | 0.0084 ±0.0055 | 0.134 ±0.008 | 0.364 |
| 2 | query_critic | 0.0161 ±0.0032 | -0.0027 ±0.0070 | 0.092 ±0.018 | 0.364 |
| 3 | arbiter_anchored | 0.0218 ±0.0012 | -0.0003 ±0.0047 | 0.163 ±0.009 | 0.545 |
| 3 | query_critic | 0.0152 ±0.0008 | -0.0051 ±0.0021 | 0.113 ±0.006 | 0.545 |

#### Rule risk by steps to go

| steps_to_go | method | MAE | signed error | relative | share of weight |
|---|---|---|---|---|---|
| 1 | arbiter_anchored | 0.0167 ±0.0006 | 0.0028 ±0.0025 | 0.113 ±0.004 | 0.250 |
| 1 | query_critic | 0.0065 ±0.0025 | 0.0041 ±0.0057 | 0.044 ±0.017 | 0.250 |
| 2 | arbiter_anchored | 0.0219 ±0.0013 | 0.0120 ±0.0028 | 0.148 ±0.009 | 0.250 |
| 2 | query_critic | 0.0119 ±0.0015 | -0.0009 ±0.0055 | 0.081 ±0.010 | 0.250 |
| 3 | arbiter_anchored | 0.0236 ±0.0037 | 0.0069 ±0.0068 | 0.160 ±0.025 | 0.250 |
| 3 | query_critic | 0.0179 ±0.0019 | -0.0065 ±0.0032 | 0.121 ±0.013 | 0.250 |
| 4 | arbiter_anchored | 0.0264 ±0.0014 | -0.0058 ±0.0142 | 0.178 ±0.009 | 0.250 |
| 4 | query_critic | 0.0234 ±0.0028 | -0.0096 ±0.0041 | 0.159 ±0.019 | 0.250 |

#### Rule risk by true probability

| bin | method | MAE | signed error | relative | share of weight |
|---|---|---|---|---|---|
| 0 | arbiter_anchored | 0.0001 ±0.0001 | 0.0001 ±0.0001 | - | 0.335 |
| 0 | query_critic | 0.0000 ±0.0000 | 0.0000 ±0.0000 | - | 0.335 |
| (0,0.01) | arbiter_anchored | 0.0034 ±0.0009 | 0.0034 ±0.0009 | 0.983 ±0.250 | 0.044 |
| (0,0.01) | query_critic | 0.0028 ±0.0004 | 0.0027 ±0.0004 | 0.812 ±0.118 | 0.044 |
| [0.01,0.05) | arbiter_anchored | 0.0123 ±0.0029 | 0.0075 ±0.0023 | 0.388 ±0.091 | 0.082 |
| [0.01,0.05) | query_critic | 0.0099 ±0.0019 | 0.0060 ±0.0014 | 0.314 ±0.061 | 0.082 |
| [0.05,0.2) | arbiter_anchored | 0.0223 ±0.0028 | 0.0100 ±0.0055 | 0.187 ±0.023 | 0.270 |
| [0.05,0.2) | query_critic | 0.0169 ±0.0017 | 0.0018 ±0.0048 | 0.142 ±0.014 | 0.270 |
| [0.2,0.8) | arbiter_anchored | 0.0529 ±0.0040 | 0.0100 ±0.0183 | 0.146 ±0.011 | 0.245 |
| [0.2,0.8) | query_critic | 0.0382 ±0.0047 | -0.0173 ±0.0096 | 0.105 ±0.013 | 0.245 |
| [0.8,1) | arbiter_anchored | 0.0861 ±0.0109 | -0.0835 ±0.0119 | 0.104 ±0.013 | 0.001 |
| [0.8,1) | query_critic | 0.0580 ±0.0168 | -0.0560 ±0.0154 | 0.070 ±0.020 | 0.001 |
| 1 | arbiter_anchored | 0.0818 ±0.0062 | -0.0818 ±0.0062 | 0.082 ±0.006 | 0.023 |
| 1 | query_critic | 0.0007 ±0.0003 | -0.0007 ±0.0003 | 0.001 ±0.000 | 0.023 |
<!-- /embed -->

Reading the tables:

- The gate quantity differs by 0.0017 to 0.0040 between critics per seed, always against the
  moment critic. Over visited states the gap is larger, about 1.4 to 1.5 times in rule MAE,
  and every seed agrees (rule MAE by seed in `b2/b2_tables.md`).
- By steps to go the gap is 0.0167 against 0.0065 with one step left and 0.0264 against 0.0234
  with four. The query critic's error grows about 3.6 times along the horizon, the moment
  critic's about 1.6 times, so they meet at the start of the episode, which is where the gate
  looks.
- States where the rule is already certain to fail: moment critic 0.0818, query critic 0.0007,
  on 2.3% of the weight. That adds roughly 0.002 to the moment critic's visited-state MAE
  (0.0818 times 0.023) and nothing at initial states.
- Same-policy caveat: the frozen policy is ARBITER's, and the query critic does worse here at
  initial states (0.0227 to 0.0247) than in its own runs (0.0156 on average, `b4_reference.md`).
  A critic trained together with its actor does better than one fitted to a fixed policy's data.

## Task B3: evidence on the four questions

Evidence only. All of it comes from `b3_tables.md`. The original runs are the five finished
ARBITER runs, 40 specifications each; the B2 critics are the shared-policy ones. Nothing was
trained for B3.

### 1. Does the error grow with the horizon as the sum of xi_t (Theorem 9)?

<!-- embed b3_tables.md :: original runs (5 seeds, own policies) -->
#### original runs (5 seeds, own policies)

| steps to go | xi_t | bound | observed sup | observed mean | sup / bound |
|---|---|---|---|---|---|
| 1 | 0.1966 ±0.0035 | 0.1966 ±0.0035 | 0.1587 ±0.0034 | 0.0035 ±0.0003 | 0.808 |
| 2 | 0.0773 ±0.0035 | 0.2739 ±0.0053 | 0.0622 ±0.0029 | 0.0050 ±0.0005 | 0.227 |
| 3 | 0.0228 ±0.0008 | 0.2967 ±0.0061 | 0.0275 ±0.0021 | 0.0075 ±0.0009 | 0.093 |
| 4 | 0.0062 ±0.0004 | 0.3029 ±0.0063 | 0.0107 ±0.0011 | 0.0095 ±0.0010 | 0.035 |

Share of (specification, moment, step) cases where observed sup > bound: 0.0000 (the theorem says 0).

Rank correlation across (seed, specification, moment) at step 0, between the bound and the observed error:

| |S| | bound vs sup | bound vs mean |
|---|---|---|
| 1 | 0.48 | 0.47 |
| 2 | 0.22 | 0.22 |
| 3 | 0.23 | 0.23 |

Growth of the observed mean error per extra step to go, against that step's xi:

| steps to go | observed mean | increase over one fewer step | xi at that step |
|---|---|---|---|
| 1 | 0.0035 | 0.0035 | 0.1966 |
| 2 | 0.0050 | 0.0015 | 0.0773 |
| 3 | 0.0075 | 0.0025 | 0.0228 |
| 4 | 0.0095 | 0.0020 | 0.0062 |
<!-- /embed -->

- **The bound holds** (observed sup error never exceeds the sum of xi; the same for the B2
  critics).
- **It is loose and does not follow the shape of the error.** At the start of the episode, which
  is the gate's step, the bound is 0.3029 and the observed sup error 0.0107 (ratio 0.035).
  The sum is dominated by the last step, where xi is 0.1966, because xi is a sup over all
  actions at visited states and includes actions the policy never takes.
- **The mean error does grow with the horizon**, from 0.0035 with one step left to 0.0095 with
  four, about 2.7 times and roughly linearly (an extra 0.0015 to 0.0025 per step). The sum of
  xi grows only 1.5 times over the same range (0.1966 to 0.3029) and xi itself falls with steps
  to go (0.1966, 0.0773, 0.0228, 0.0062). So Theorem 9 is true here but does not explain the
  growth.
- **The bound does not rank specifications well** at the start: rank correlation with the
  observed error is 0.48 for single moments and 0.22 to 0.23 for pairs and triples.
- The B2 critics show the same picture (same table in `b3_tables.md`, second block).
- Together with B2: the gap to the query critic is largest at one step to go, so it does not come
  from horizon accumulation.

<!-- embed b3_tables.md :: 2. Budget input (slack) scale and error near the failure boundary -->
### 2. Budget input (slack) scale and error near the failure boundary

5 ARBITER runs, 40 specifications each (first of the gate check). The networks receive the raw slack c = b - (discounted reward so far), with the failure event decided by its sign at the end. Distance is the smallest |c| over the tasks the rule uses.

| distance to boundary | share of weight | rule MAE | rule signed error | |S| = 1 moment MAE |
|---|---|---|---|---|
| [0.5, 1) | 0.835 | 0.0179 | 0.0034 | 0.0149 |
| [1, 2) | 0.099 | 0.0277 | 0.0063 | 0.0117 |
| [2, inf) | 0.066 | 0.0391 | 0.0128 | 0.0163 |

Range of the slack values the network is fed, by step (task coordinates the rule uses, visit-weighted):

| t | min | max | mean | std | share below 0 | share within 0.05 of 0 |
|---|---|---|---|---|---|---|
| 0 | 0.50 | 2.50 | 1.55 | 1.00 | 0.000 | 0.000 |
| 1 | -0.50 | 2.50 | 0.92 | 1.08 | 0.279 | 0.000 |
| 2 | -1.50 | 2.50 | 0.27 | 1.16 | 0.388 | 0.000 |
| 3 | -2.50 | 2.50 | -0.38 | 1.25 | 0.610 | 0.000 |

Range of every input of the critic (training split and environment):

| input | values | range |
|---|---|---|
| state | one-hot, 2 states | 0 or 1 |
| slack c (tasks the rules use) | b in [0.5, 2.5] minus reward so far | -2.5 to 2.5 |
| t / T | T = 4 | 0 to 0.75 |
| preference omega | gain-only or Dirichlet(1) | each in [0, 1], sums to 1 |
| limit delta | 3 training values | 0.05 to 0.2 |
<!-- /embed -->

- The slack takes values from -2.5 to 2.5 with a standard deviation of 1.00 to 1.25 by step,
  the same order as the other inputs. Rewards are 0 or 1 and budgets 0.5 or 2.5, so slack is
  always a half-integer: **no visited state is closer than 0.5 to the failure boundary**
  (smallest distance bin [0.5, 1), 83.5% of the weight). Resolution near the sign change is
  not a problem here.
- Error does not concentrate near the boundary. It is higher where the slack is far from it
  (rule MAE 0.0391 at distance 2 or more, 0.0179 at [0.5, 1)). I did not investigate why; with
  no state near the boundary it is not a resolution problem.
- The one small input is the limit delta, 0.05 to 0.2, against order-one values elsewhere. The
  handoff records that scaling it by 10 did not help on CorrMDP (a test on the whole actor and
  critic); I did not test the moment critic alone.
- Verdict: **no evidence that input normalization causes the gap.**

<!-- embed b3_tables.md :: 3. Loss weighting across moments and how errors add up in the rule -->
### 3. Loss weighting across moments and how errors add up in the rule

The critic loss averages the cross-entropy over all outputs, so every moment has the same weight, whatever its coefficient alpha_S in the rule. The rule error is sum_S alpha_S * (moment error). 'Contribution of |S| = k' is that sum restricted to subsets of size k. Visit-weighted over all steps and specifications.

| |S| | MAE, all moments of this size | MAE, moments the rule uses (alpha != 0) | MAE, moments the rule does not use | share of moments the rule uses | mean |contribution to rule| | RMS contribution | share of squared contribution |
|---|---|---|---|---|---|---|---|
| 1 | 0.0147 | 0.0183 | 0.0144 | 0.08 | 0.0072 | 0.0217 | 0.253 |
| 2 | 0.0053 | 0.0115 | 0.0042 | 0.15 | 0.0165 | 0.0348 | 0.652 |
| 3 | 0.0030 | 0.0067 | 0.0028 | 0.05 | 0.0036 | 0.0133 | 0.095 |

| quantity | value |
|---|---|
| rule MAE (clipped to [0, 1]) | 0.0203 |
| rule RMS error | 0.0367 |
| mean |signed sum of contributions| | 0.0203 |
| mean root-sum-of-squares of the three contributions (independent errors) | 0.0244 |
| mean worst case, sum |alpha_S| |error_S| | 0.0281 |
| mean sum |alpha_S| over the basis | 2.43 |

Correlation between the contributions of different sizes (uncentred, visit-weighted); a strongly negative value means errors cancel in the rule:

| sizes | correlation |
|---|---|
| 1 and 2 | -0.05 |
| 1 and 3 | 0.00 |
| 2 and 3 | -0.47 |
<!-- /embed -->

- The loss gives every one of the 26 moments the same weight, but a rule decodes with few of
  them (8%, 15% and 5% of the moments of size 1, 2 and 3 in this table).
- **The moments a rule uses are less accurate than the average moment of their size:** 0.0183
  against 0.0147 for singles, 0.0115 against 0.0053 for pairs, 0.0067 against 0.0030 for triples
  (about 2.2 times for sizes 2 and 3).
- **Pairs carry the rule error:** 65% of its squared size, singles 25%, triples 10%.
- **Errors do not blow up.** The rule MAE (0.0203) is below the worst case from adding absolute
  errors (0.0281), and the contributions of pairs and triples are negatively correlated (-0.47).
  The sum of |alpha| over the basis is 2.43 on average. Amplification by the decoding
  coefficients is not what makes the rule less accurate than the query critic's single output.
- So the rule error comes from moderate error in a few moments the loss does not single out,
  added up; it is not caused by one bad moment or by large coefficients.

<!-- embed b3_tables.md :: 4. Does one head for all moments hurt the higher orders? -->
### 4. Does one head for all moments hurt the higher orders?

No separate-head model was trained, so this cannot be answered by comparison. Two things can be measured. A joint failure cannot be likelier than any of its parts: m_S <= m_(S minus one event). The exact moments always satisfy this (checked). 'Violation' counts critic outputs that break it by more than 0.001. The spread is the mean absolute difference between the two ensemble heads, which are separately initialised networks on the same inputs, trained on the same targets.

| |S| | moment MAE | head spread | share of states with a violation | mean violation size |
|---|---|---|---|---|
| 1 | 0.0147 | 0.0046 | - | - |
| 2 | 0.0053 | 0.0016 | 0.066 | 0.0011 |
| 3 | 0.0030 | 0.0007 | 0.039 | 0.0003 |
<!-- /embed -->

- **This cannot be settled without training** (a model with separate heads per order). What
  could be measured does not show interference: the critic's moments break the nesting rule
  (a joint failure no likelier than its parts) in 6.6% of states for pairs and 3.9% for triples,
  by about 0.001 and 0.0003, far below the moment errors (0.0053 and 0.0030).
- The two ensemble heads agree with each other much more than with the truth (spread 0.0046,
  0.0016, 0.0007 against errors 0.0147, 0.0053, 0.0030). The error is a shared bias, so the
  ensemble does not reveal it, and a second head would not either.
- Relative error rises with order (B2, moments by size: 0.105, 0.164, 0.257), but absolute error
  falls, and the query critic's rule error is also large in relative terms for small risks
  (0.314 in the bin [0.01, 0.05), against 0.388 for the moment critic's rule). That points to a
  small-target effect, not to sharing.

### Proposed fixes, at most three, ranked by expected gain

I ran none of these. Gains are expectations with their basis, not results.

1. **Train the moment critic on the rule it is asked about, too.** Add a loss on the decoded
   risk of the training formula (the sum of alpha times the moments, against the same
   bootstrapped target the query critic uses), or weight each moment's loss by its |alpha| for
   the formula in the batch; the moment heads stay for unseen formulas. Basis: section 3. If
   the used moments of sizes 2 and 3 reached the average error of their size (about 0.46 times
   their error now), scaling the three contributions in the table gives a rule RMS error about
   0.57 times the present one. That is arithmetic on the table, **a ceiling, not a forecast**.
   **B2 bounds it from the other side:** the query critic, which is trained on the rule directly,
   is only 0.0029 better at the gate quantity, so parity with it recovers at most about that
   much, and the query critic itself is above 0.02 there.
2. **Give both critics more fitting capacity on the fixed data** (more iterations or a larger
   batch at the same learning-rate schedule), and check the error against iterations. Basis: B2
   and section 1. With one step left the targets are exact, yet both critics have error (0.0167
   and 0.0065), so part of the gate miss is under-fitting that applies to both, and it is the
   only item here that could bring the gate quantity below 0.02 for the query critic as well. I
   cannot size the gain from existing files: B2 kept only final checkpoints, so there is no
   learning curve. A 1-seed run with checkpoints every 5,000 iterations would give one.
3. **Settle decided events structurally.** Where an event is already certain, the true moments
   are 0 or 1, and the moment critic misses them by 0.0818 (rule certain to fail) against
   0.0007 for the query critic. Feeding the critic the settled-event indicators, or clamping those
   moments, removes this. Basis: B2, rule risk by true probability. Expected gain: about 0.002 of
   the visited-state MAE and none at the initial states the gate measures (no initial state is
   settled). I rank it last because it cannot change the gate result.

Not proposed, for lack of supporting evidence: rescaling the slack or the limit input, and
separate heads per order (section 4 can neither support nor exclude it).

## Task B4: protocol and expected result (written, not run)

**Goal.** An evaluation that the return bank (`arbiter/baselines/return_bank.py`) cannot
answer. The bank keeps one array of total returns `(N, d)` per library policy: 32 policies, 10,000
episodes each, from the initial distribution (uniform over the two states), at the training
budgets. It stores no initial state, no prefix, and nothing for a policy that is not in the
library. It can answer: the risk of a library policy under any rule and any grid threshold.

**Setting.** The 10 finished runs (5 ARBITER, 5 query critic) on CorrMDP (5 tasks, horizon 4,
grid 0.5, 1.5, 2.5), frozen; nothing is trained. Queries: validation and probe splits only; no
test query. Ground truth is exact (`exact_return_law`, `eval/optimum.py`). Fresh random streams
for any new draw (this needs a `b4` entry in `STREAMS` in `arbiter/eval/rollout.py`; no split
or gate is touched). Mean and 95% t interval across the 5 seeds, paired by specification.

**Two kinds of bank.** The plain return bank above is the baseline of README 7.2. A stronger
**labelled bank** that also stores each episode's initial state and per-step (state, slack) is
not in the README. I propose reporting both, so that nothing is credited to ARBITER that a
labelled bank also does.

| arm | the question | plain bank | labelled bank | critics | primary metric | ARBITER counts as ahead if |
|---|---|---|---|---|---|---|
| A. New policies | risk of the policy the actor would run for an unseen preference, limit or rule (budgets inside the grid), before running it | no episodes of it, so no answer; proxy: pooled risk of the nearest library policy | same, no gain | `initial_risk` of the actor at the new specification | risk MAE and false-accept rate (claimed risk <= limit but true risk above) against the number of fresh episodes the bank may use: 0, 10, 30, 100, 300, 1,000 | MAE below the 0-episode proxy, and no larger false-accept rate, intervals excluding zero; the break-even number of episodes is reported |
| B. Budget beyond the grid | budgets of 3.5 on one or more tasks (the grid ends at 2.5) | must treat the event as certain (README 5.3), a valid but weak bound | same | slack input outside the range seen in training (-2.5 to 2.5, `b3_tables.md`), so an extrapolation | width of the bank's bound against critic error, and critic false-accepts | critic error below the bank's bound width without more false-accepts |
| C. Initial-state shift | start only in `normal`, only in `stressed`, or 25/75 and 75/25 | answers for the 50/50 mix only; error is |0.5 - p| times the gap between the two start states' risks | answers exactly, up to sampling noise | critics are conditioned on the state, take the state-wise values and mix them | risk MAE | not a separating arm: reported to show what the plain bank gets wrong, not as an ARBITER win |
| D. Mid-episode replanning | at step 1 or 2, from the realized (state, slack), the risk of continuing | no answer (no prefix kept) | answers only for library policies from augmented states they visited | critic at the augmented state | risk MAE by steps to go, and the exact gain a replanner could get: closed-loop minimum failure probability (`eval/optimum.py`) against the best open-loop library mixture at the same limit | critic error below the labelled bank's, and a closed-loop gain above 0.02 in failure probability on at least a third of the queries, otherwise the arm cannot separate anything in this environment |

Notes on the design:

- **Why budgets between grid points are not an arm.** Returns are sums of 0/1 rewards, so
  the event Z <= b only changes at integers; any budget between grid points gives the same
  event as the grid point above it. Only budgets above the grid (arm B) differ.
- **Cost axis.** A bank can usually run more episodes. The critics are only useful where it
  cannot, so every arm reports the bank's error as a function of the episodes it is allowed
  (arm A, and D for new policies), and the number of episodes at which it overtakes the critic.
- **Run time.** `b2/benchmark.txt` gives 9.4 s per specification for the exact computation of
  both critics of one seed on this CPU. A first pass of 96 specifications (24 validation
  queries with gain-only and three fresh preferences) on 5 seeds is about 4,500 s on one core,
  about 25 minutes on three. Arm A's fresh-episode sampling is cheap by comparison. The
  estimate excludes arms B to D, which need their own exact computations.
- **What I will not do:** change the gate, any split, or read the test queries; pool the
  dependence-shift experiment with these.

### Expected result

My expectation, from the numbers below and not a result, is that **B4 will not show an
advantage for the moment critic in CorrMDP**.

<!-- embed b4_reference.md :: Risk MAE of the critic | Direct mode on unseen queries: signed risk error and limit violations | Fresh episodes a return bank needs to match each critic's risk MAE -->
### Risk MAE of the critic

| method | set | specifications per seed | risk MAE |
|---|---|---|---|
| arbiter_anchored | training specifications (the gate, initial states) | 165 | 0.0275 ±0.0043 |
| arbiter_anchored | validation queries | 24 | 0.1129 ±0.0200 |
| arbiter_anchored | order-5 probe queries | 228 | 0.1015 ±0.0606 |
| query_critic | training specifications (the gate, initial states) | 165 | 0.0156 ±0.0021 |
| query_critic | validation queries | 24 | 0.1010 ±0.0232 |
| query_critic | order-5 probe queries | 228 | 0.2065 ±0.1282 |

### Direct mode on unseen queries: signed risk error and limit violations

| method | set | estimate minus exact (negative: risk underestimated) | share of policies over their limit |
|---|---|---|---|
| arbiter_anchored | val | -0.0667 ±0.0184 | 0.725 ±0.046 |
| arbiter_anchored | probe | -0.1015 ±0.0606 | 0.386 ±0.194 |
| query_critic | val | -0.0217 ±0.0158 | 0.800 ±0.067 |
| query_critic | probe | -0.1845 ±0.1405 | 0.644 ±0.261 |

### Fresh episodes a return bank needs to match each critic's risk MAE

A bank that runs N new episodes of the policy estimates its risk by a frequency. Its mean absolute error is at most sqrt(2/pi) * 0.5 / sqrt(N) (normal approximation, worst case p = 0.5). Solving for N at each critic MAE above gives the break-even number of episodes; fewer episodes than this and the critic is more accurate by this measure, more and the bank is.

| method | set | mean risk MAE | break-even episodes N |
|---|---|---|---|
| arbiter_anchored | val | 0.1129 | 13 |
| arbiter_anchored | probe | 0.1015 | 16 |
| query_critic | val | 0.1010 | 16 |
| query_critic | probe | 0.2065 | 4 |

Environment: corr_mdp, 5 tasks, horizon 4, library of 32 policies.
<!-- /embed -->

- **Arm A.** On unseen queries the moment critic's risk MAE is 0.1129 (validation) and 0.1015
  (probe) against 0.1010 and 0.2065 for the query critic. It underestimates risk (signed
  error -0.0667 and -0.1015), and 72.5% (validation) and 38.6% (probe) of its direct-mode
  policies are over their limit. A bank that may run about 13 to 16 episodes of the new policy
  already matches that error (last table). So ARBITER can only be ahead where new-policy episodes are unavailable, which is not the
  case in this simulator. Against the query critic I expect no clear difference on validation, and
  I would not claim one on the probe set from overlapping intervals.
- **Arm B.** I expect the critic to be unreliable at slack 3.5, outside everything it saw in
  training; the bank's bound is weak but valid. I expect the bank to win on safety.
- **Arm C.** The plain bank's error is |0.5 - p| times the gap between the two starts' risks,
  up to half that gap. A labelled bank has no such error. Nothing here favors ARBITER over it.
- **Arm D.** Critic error at mid-episode states is already in B2: rule MAE 0.0167 to 0.0236
  (moment critic, 1 to 3 steps left) against 0.0065 to 0.0179 (query critic). I expect the same
  order again, and the closed-loop gain may be too small to matter in a 2-state, horizon-4
  problem; the exact computation decides that first and cheaply.
- **Overall.** This repeats README risks 1 and 2 (section 11): direct query critic as good as
  ARBITER, and the return bank dominating in a small setting. The test that could separate them
  needs a state space the bank cannot enumerate or a budget on new-policy episodes, which belongs
  to M4 (`ResourceAlloc`, DST), not CorrMDP. If B4 runs, I suggest also fixing in advance the
  sampling budget at which the claim is made.

## What I did not do

- No seeds 3 and 4 in B2 (time limit, above); no extra training for B3; B4 not run.
- B3 uses the first 40 of the 165 gate specifications per run, to keep each run near 5
  minutes. The B1 tables (all 165) agree on the main numbers (moment MAE 0.0148 / 0.0055 / 0.0030
  by size).
- The old B1 tables in this report were produced on the Linux CPU machine; B2 and B3 on this
  one, so they are not bit-comparable. Gate-quantity values are close (0.0257 to 0.0268 in B2
  against 0.0275 on average for the original runs).
