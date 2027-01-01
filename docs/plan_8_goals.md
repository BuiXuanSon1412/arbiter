# Plan: do blocks beat the joint critic with more goals?

Status: **approved on 2027-01-01**, including `splits8/` and evaluation by simulation.

## Question

The paper's main contrast is blocks against learning the full joint outcome. With 5 goals the
two are about tied (`results/m3_tradeoff/report.md`). Do blocks get more reward than the joint
return critic, at the same rate of broken limits, with 8 goals?

The guess is that 64 predicted outcomes describe 256 failure patterns poorly. It is untested.

## What runs

`CorrMDP` with 8 goals (`rho = kappa = 0.5`, horizon 4, same thresholds and limits as now).

| Method | Blocks predicted | Time per run on the laptop CPU, one thread |
|---|---|---|
| Blocks, three levels | 93 | 1.1 h |
| Joint return critic, 64 samples | none | 5.0 h |

5 seeds each, 20,000 iterations, batch 1,024: **10 runs, aimed at 10 hours or less** on the
GPU machine. Two-level blocks are left out. A joint critic with 256 samples is run only if
blocks come out ahead, to rule out that the sample count explains the gap.

**Timed first, before the runs** (about 15 minutes): both methods on the CPU and on the RTX 5070,
alone and with several running together. Training has never been timed on that GPU. The faster
set-up is used for both methods. If 10 runs would still exceed 10 hours, iterations drop to
10,000 for both methods; that is decided from the timing, before any result is seen.

## New query splits (needs approval, rule 7)

Written to `splits8/`; the existing `splits/` stay untouched. Rules are drawn at random,
because listing every rule is only possible up to about 5 goals.

- Train: rules on 1 to 3 goals.
- Validation: other rules on 3 goals.
- Probe (the comparison): rules on 4 to 6 goals, none equivalent to a training rule.
- No test split. It is not needed to answer this question.

## Changes to code (tests first)

1. Random rule sampler and `splits8/` with hashes.
2. Evaluation by simulation, 10,000 episodes per policy and rule with exact binomial
   intervals (README 7.3), because exact evaluation needs about 200 million transitions per
   policy at 8 goals. This also replaces the exact checks made during and after training.
3. Which rules some policy can satisfy is still computed exactly.

Certifying is not part of this test: counting already wins there.

## Decision rule, fixed before any run

Blocks are "ahead" only if, on the probe rules, their best reward minus the joint critic's is
above zero with the 95% interval over 5 seeds excluding zero, at **both** 20% and 30% of rules
broken. A seed that cannot reach a rate counts against that method.

- Ahead: the paper's claim is about acting with many goals. Continue to M4 on that basis.
- Not ahead: drop the claim that blocks beat the joint outcome, and decide between the
  partial-records direction and rewriting the paper around what was measured.

## Time

The abstract is due 14 January. Code and tests take a few hours, the runs up to about 10 hours,
and evaluation a few hours more: about 1 to 2 days if nothing fails.
