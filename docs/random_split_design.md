# One design: random split, one severely skewed hospital

Janna's concern (2026-12-14): the balanced / moderate / severe designs, where every hospital is
built to a demographic recipe, are not how real hospital networks look. From this branch on there
is **one design**, `random_one_skewed`:

- **Data: the entire PTB-XL MI / normal set.** Every patient with a clear MI (likelihood ≥ 50) or a
  clearly normal ECG, one ECG per patient (their first): **11,908 patients**, 3,510 MI.
  Earlier runs used a capped subset of 5,915 (at most 900 patients per cohort × diagnosis cell).
- **Partition.** Every patient goes to one of six hospitals uniformly at random, except that
  **hospital 1 only takes women** (YF and OF). It takes a random third of the women, so it is about
  as large as the others. Hospitals 2–6 are random mixes of everyone, with the cohorts' natural MI
  rates. Patients never cross hospitals; train / val / test follow PTB-XL's folds (1–8 / 9 / 10).
  `--skewed-group` picks another group (men, older, younger, or a single cohort).
- The earlier designs are still in the code (`step1_partition.py --all-designs`) so older results
  can be reproduced, but every script now defaults to `random_one_skewed`.

## Partition on the full data (seed 42)

| Hospital | Records | Train | % MI | % YM | % OM | % YF | % OF |
|---|---|---|---|---|---|---|---|
| 1 Women's hospital | 1,999 | 1,642 | 21.8 | 0 | 0 | 44.1 | 55.9 |
| 2 | 1,907 | 1,521 | 32.8 | 23.9 | 36.8 | 17.1 | 22.3 |
| 3 | 1,932 | 1,530 | 29.6 | 24.6 | 34.8 | 17.2 | 23.4 |
| 4 | 2,057 | 1,638 | 29.7 | 22.3 | 36.0 | 18.5 | 23.2 |
| 5 | 1,967 | 1,532 | 32.3 | 23.9 | 38.3 | 16.2 | 21.6 |
| 6 | 2,046 | 1,637 | 31.0 | 24.8 | 35.1 | 16.1 | 23.9 |

Training records per cohort: YM 1,830 (19% MI), OM 2,858 (50% MI), YF 2,113 (5% MI), OF 2,699 (34% MI);
9,500 in all, 2.0× the 4,717 of the earlier subset.

## How to run (Mac, CNN)

```
bash run_random_split.sh            # from a checkout of this branch; logs in results/cnn_logs/rs_*.log
```

| Step | What | Time on the M4 |
|---|---|---|
| 1 | Download the entire set into `data_full/` (reuses the ECGs already in `data/raw`) | ~5 min |
| 2 | Partition (only this design) | seconds |
| 2b | `report_hospitals.py`: ECGs and MI per hospital × cohort; picks the most evenly mixed hospital | seconds |
| 3 | Contribution across the whole federation: 16 coalitions × 5 seeds, Shapley + LOO + AUROC + per-cohort test metrics + cohort-order spread | ~45 min |
| 3b, 3c | The same inside hospital 1 (women only) and inside the most evenly mixed hospital, each training alone | ~15 min each |
| 4 | Leave-one-out vs Shapley table for all three | seconds |
| 5 | Hospital training order: 3 modes × 6 hospital orders × 2 seeds, no coalition retraining | ~40 min |

Total about 2 h. Outputs: `results/contribution/random_one_skewed__mi-natural[__hospital<k>-local]/torch/contribution.md|json`,
`results/hospitals/random_one_skewed/hospitals.md`, `results/institution_order/torch_random_one_skewed/`.

## Per-hospital contribution and training order (for the slides)

`exp_contribution.py --hospital k --scope local` trains hospital k alone on every coalition of its own
cohorts (validated on the pooled validation set of all hospitals) and reports, for that hospital, the
cohort mix, Shapley / leave-one-out / AUROC shares, the single-order min / max over all 24 cohort
orders, and each cohort's credit when added first vs last. Running it for hospital 1 and the most even
hospital gives the side-by-side comparison for "does training order matter".

`--scope federation` instead keeps the other five hospitals training and cuts only hospital k's data.
On the fast model, one hospital's cohorts then move the global validation loss by under 0.001, inside
the seed noise, so shares are meaningless; that is why `local` is the default.

Fast-model check (numpy, 2 seeds) of the two hospitals:

| | Hospital 1 (women only) | Hospital 4 (most even) |
|---|---|---|
| Shapley share, loss | YF −1%, OF 101% | YM 27%, OM 44%, YF −5%, OF 34% |
| Single-order range, widest cohort | OF 98% to 104% | OM 12% to 121% |
| Kendall's W over the 24 orders | 0.60 | 0.35 |
| Credit when added first vs last | (two cohorts only) | YM 65% vs 3%, OM 82% vs 14%, OF 73% vs 3% |

So on the fast model, cohort order barely matters in the women-only hospital (two cohorts, one of which
carries almost all the MI cases) and matters a lot in the mixed hospital; Shapley removes it in both.

**Where the times come from.** The Mac logs (`results/cnn_logs/q2_3…q3_1`) show one 45-run
contribution study (15 coalitions × 3 seeds) on the 4,717-record subset took 12–15 min, about
18 s per coalition run. Training time scales with records, and the full set has 2.0× as many,
so a coalition run takes ~35 s: ~45 min for 5 seeds (~30 min for 3). A run on all four cohorts
takes ~65 s, so step 5's 36 runs take ~40 min. A hospital training alone has ~1/6 of the records,
so its 80 runs take ~15 min.

## Fast-model check in the container (numpy backend, 2 seeds, not for the paper)

The pipeline runs end to end on the full data. On the logistic model, YF's Shapley share on
validation loss is −0.3% (pull ≈ 0) and 22.6% on AUROC; YM 27.5%, OM 37.6%, OF 35.3%. YF has only
5% MI in the full data (126 MI patients in all), which is why its loss share is near zero.
