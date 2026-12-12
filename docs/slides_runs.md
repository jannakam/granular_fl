# Extra CNN runs for the final slides

Added on branch `claude/project-thread-kte7es` (built on `claude/project-thread-oncj7b`). All changes are additive:
existing scripts and results behave as before.

| Gap | What | Command | CNN runs | Rough time (M4, ~2.6 min/run) |
|---|---|---|---|---|
| 2 | Leave-one-out from runs already finished (no training) | `python summarize_loo.py results/contribution/*/torch` | 0 | seconds |
| 2, 6 | Contribution on balanced with LOO + per-cohort test performance (full model and each leave-one-cohort-out model) | `python exp_contribution.py --backend torch --design demo_balanced --seeds 0 1 2 --no-step4` | 45 | ~2 h |
| 5 | Size control: every cohort cut to YF's MI and normal counts | `python exp_contribution.py --backend torch --design demo_balanced --cohort-mi matched --seeds 0 1 2 --no-step4` | 45 | ~1.5 h (smaller data) |
| 3 | Membership inference on the global model + DP on updates as the fix | `python step6_attacks.py --backend torch --design demo_severe --clip 1.2 --only A6 A7` | 5 | ~15 min |
| 4 | The old deck's severely skewed design, under the new definition | `python exp_contribution.py --backend torch --design controlled_severe --seeds 0 1 2 --no-step4` | 45 | ~2 h |
| 6 | Younger women end to end (report only) | `python report_walkthrough.py --design demo_balanced --backend torch` | 0 | seconds |

If the queued `demo_balanced` contribution run has not started yet, running it from this branch (with
or without `--no-step4`) covers row 2 and saves ~2 h.

## Fast-model check on the real ECGs (numpy backend, 2 seeds, not for the slides)

- Shapley share of YF: 2.3% on validation loss (confidence) but 24.0% on AUROC (ranking).
- Leave-one-out gives YF 13.5%; LOO values add up to far less than v(all), since the cohorts overlap.
- Size control: with every cohort cut to 779 records (13% MI), YF's share is 21.3% (pull 0.85), so most
  of YF's low natural share comes from its small number of MI cases, not from who the patients are.
- Membership inference on the fast (logistic) model is a coin flip (attack AUROC 0.49); the CNN, which can
  memorise, is the real test. DP on updates (z = 1, ε ≈ 41 over 30 rounds) costs 0.012 AUROC and pushes the
  leaked-update mix inference back to guessing level (TVD 0.53 vs 0.47 for guessing the pooled mix).
