# Plan: repeat the 8-goal test with the fixed rule reader

Status: **approved on 2027-01-02**, including the fresh probe rules and 6 to 10 GPU hours.
Written before any of these runs.

## Why repeat it

The first test (`docs/plan_8_goals.md`) ended **not ahead** (`results/m3_eight/report.md`). That
result stands and is reported next to this one. A diagnosis made afterwards
(`results/m3_eight/why/report.md`) found a fault in the rule encoder that both methods share:
training rules join at most 2 parts, new rules join up to 12, and the encoder adds parts up, so
its summary is far larger on new rules than in training.

The fix was chosen from three pilots of blocks, seed 0, on the old probe rules
(`results/m3_encoder_pilot*`). The old probe is therefore a development set now.

## What changes, for both methods alike

- `rule_pool=mean`: average a rule's parts instead of adding them.
- `rule_norm=true`: normalize the summaries.
- `rule_rewrites=10`: in training, show rules in longer but equivalent forms. No new rule is
  trained on.

The fix was chosen on blocks only, which may favour blocks slightly.

## Rules

`splits8_fresh/`: training and validation are copied unchanged from `splits8/`. The probe has 36
rules that `splits8/` never uses, even with the goals renamed: 8 on 4 goals, 12 on 5, 16 on 6.
Only 8 on 4 goals were left, so this probe is slightly harder than the old one (12, 12, 12), and
results should not be compared across the two probes. The locked test split was not read.

## Runs

Blocks (three levels) and the joint return critic, seeds 0 to 4, 20,000 iterations, batch 1,024:
10 runs. The evaluation refuses runs trained with other settings.

## Decision rule (unchanged)

Blocks are "ahead" only if, on the fresh probe rules, they are ahead at **both** 20% and 30% of
rules broken, as defined in `scripts/m3_eight.py`.

- Ahead: claim it for acting on new rules with 8 goals, and report both tests. Before the claim
  goes in the paper, run a joint critic with 256 samples, as the first plan requires.
- Not ahead: stop improving the method, and write the paper as an honest comparison.

There is no third repeat.

## Commands

From the repository folder, in Git Bash on the GPU machine. Training can be stopped and started
again with the same command.

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1
mkdir -p results/m3_eight_fresh
PY=.venv/Scripts/python
COMMON="env=corr_mdp8 config.device=cuda config.batch_size=1024 config.rule_pool=mean config.rule_norm=true config.rule_rewrites=10"
OPTS="--seeds 0 1 2 3 4 --train-only --splits splits8_fresh --results results/m3_eight_fresh"

# 1. Train, both methods side by side
$PY -u scripts/run_seeds.py $COMMON config.rule_loss=1.0 --methods arbiter_anchored $OPTS >> results/m3_eight_fresh/blocks.log 2>&1 &
$PY -u scripts/run_seeds.py $COMMON --methods joint_mmd $OPTS >> results/m3_eight_fresh/joint.log 2>&1 &
wait

# 2. Evaluate, then report
$PY scripts/m3_eight.py --fresh --methods arbiter_anchored &
$PY scripts/m3_eight.py --fresh --methods joint_mmd &
wait
$PY scripts/m3_eight.py --fresh --report
```

`rule_loss` is set for blocks only, as in the first test: the joint critic has no such loss.
