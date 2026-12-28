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
