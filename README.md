# The Granular Global Model — federated simulation code

Code for the methodology in *Estimating Age- and Sex-Based Cohort Contributions in Federated
Myocardial Infarction Detection*: PTB-XL ECGs split across six simulated institutions, a CNN
trained locally at each one and combined by FedAvg under secure aggregation, cohort
contributions estimated by gradient alignment, and checked against reference Shapley values.

Cohorts: **YM** younger men (<55), **OM** older men (55+), **YF** younger women (<55), **OF** older women (55+).

## Methodology step → code

| Step in the abstract | Where | Run with |
|---|---|---|
| 1. Prepare dataset and simulated clients | `step1_download.py`, `step1_partition.py` | already done; files in `data/` |
| 2. Measure demographic and label skew | start of the federated run | `step2_5_federated.py` |
| 3. Train a federated baseline | the local model: `cohort_fl/model.py`; local-only training: `step3_local_models.py`; FedAvg: `step2_5_federated.py` | both scripts |
| 4. Estimate demographic contribution | during each FedAvg round | `step2_5_federated.py` |
| 5. Preserve privacy | secure aggregation (`cohort_fl/secagg.py`), DP noise and accounting (`cohort_fl/privacy.py`), minimum cohort size, `--measure-every` | `step2_5_federated.py` |
| 6. Evaluate privacy protection (attacks) | `cohort_fl/attacks.py`, `cohort_fl/secagg_dropout.py` | `step6_attacks.py` |
| 7. Validate against reference Shapley values | 16-coalition retraining (`cohort_fl/ground_truth.py`); pooled analysis | `step7_reference_shapley.py`, `summarize.py` |

## Redesign: contribution definition, training order and attacks

Added on branch `claude/project-thread-oncj7b`. The original steps below are unchanged.
`docs/simulation_model.md` maps every moving part, every message and the threat model;
`docs/real_data_findings.md` has first results on the real ECGs (fast model) and
`docs/synthetic_findings.md` on synthetic data. If physionet.org is blocked or slow,
`python step1_download.py --mirror aws` downloads the identical files from PhysioNet's AWS copy.

**Contribution is defined** as each cohort's Shapley value, where the value of a set of cohorts is
the drop in validation loss of the federated model trained on those cohorts only, averaged over
seeds. Data share is the null baseline; pull = Shapley share ÷ data share. Shapley averages each
cohort's marginal gain over all 24 orders in which cohorts could be added, so it does not depend
on training order.

| Script | What it does |
|---|---|
| `exp_contribution.py` | seed-averaged Shapley with bootstrap intervals (pooled, cohort-balanced and AUROC utilities), 4 × 4 cross-contribution matrix, training-order spread over all 24 orders (`--sequential` also trains in stages), and the Step 4 estimates scored against the definition |
| `exp_validate_estimator.py` | planted truth (scrambled labels, MI cases removed) and a permutation null that gives a p-value per cohort |
| `step6_attacks.py` | Step 6: server collusion, dropout lie (pairwise vs double masking), demographic inference from a leaked update, dishonest institution inflating a cohort, poisoning institution |
| `exp_institution_order.py` | institution training order: sequential and staggered training over many institution orders, against parallel FedAvg, in the balanced / moderate / severe demographic scenarios |
| `run_redesign.py` | the contribution, validation and attack scripts over designs × cohort MI levels |

**Scenarios.** `demo_balanced`, `demo_moderate` and `demo_severe` (Step 1) are the demographic
scenarios: the same age/sex mix everywhere, somewhat different mixes, or specialised institutions
(women only, men only, older only, ...). Rerun `python step1_partition.py` to create them; the
earlier designs come out unchanged. Two kinds of skew are kept apart: `--design` moves records
between institutions (institution skew); `--cohort-mi natural|even|moderate|severe` changes the MI rate inside each cohort's
training data (`cohort_fl/scenarios.py`). Validation and test records never change.

**No data at hand?** Add `--backend numpy --synthetic` to any of the new scripts. It uses
synthetic feature vectors with the same counts and partitions (`cohort_fl/synthetic.py`) and runs
in seconds to minutes. Tests: `python tests/test_redesign.py`.

**Cost on real data.** Each Shapley estimate retrains 15 coalitions per seed, so
`exp_contribution.py` with 5 seeds is about 75 federated trainings (`--sequential` adds 48 more
short ones), and `exp_validate_estimator.py` repeats that for every check and shuffle. With the
CNN, start with one design, 3 seeds and `--permutations 10`, or run the grid on a GPU.

## The data (Step 1, already run)

5,915 ECGs from PhysioNet PTB-XL v1.0.3, one per patient, 100 Hz, 10 s, 12 leads:
2,315 MI and 3,600 normal. Up to 900 patients from each cohort × diagnosis cell; all MI cases in
the scarce cells are kept (YF 126, YM 389), so the cohorts keep their natural MI rates (YF 12%,
YM 33%, OF 47%, OM 50%).

- **MI** = any MI statement with likelihood ≥ 50.
- **Normal** = NORM ≥ 50 and no MI, ST/T, conduction or hypertrophy statement.
- **Excluded:** MI only suspected, or other disease.

**Splits.** Train, validation and test follow PTB-XL's patient-level folds (1–8, 9, 10). No
patient appears at two institutions or in two splits.

**Five partition designs**, all over the same records. `data/partitions/overview.md` has every
institution's mix.

| Design | Institutions | Mean TVD (cohort × diagnosis) |
|---|---|---|
| `realistic` | 1 Cardiac referral centre (63% MI, mostly older men), 2 Women's hospital (97% women), 3–4 General hospitals A/B, 5–6 Private clinics A/B (young, 18% MI) | 0.28 |
| `controlled_even` | random splits of each cohort × diagnosis cell, chosen to hit a target skew | 0.05 |
| `controlled_mild` | 〃 | 0.20 |
| `controlled_moderate` | 〃 | 0.35 |
| `controlled_severe` | 〃 | 0.50 |

Every design keeps each cohort at ≥ 3 institutions with ≥ 40 training records. So no cohort is
withheld by the minimum-cohort-size rule unless you tighten it.

## The local model

`cohort_fl/model.py`, **ECGNet**: a 1-D residual CNN with about 310k parameters.

- **Input:** `(batch, 12, 1000)`, millivolts, with each lead's median subtracted.
- **Output:** one logit per ECG; sigmoid of the logit = P(MI).
- **Layers:** stem conv (kernel 15) → 4 residual blocks (32→32→64→64→128 channels, each halving
  the length) → global average pool → dropout 0.2 → linear.
- **Normalisation:** GroupNorm, not BatchNorm. BatchNorm's running statistics differ between
  skewed institutions and break model averaging.
- **Local training:** AdamW, lr 1e-3, weight decay 1e-4, batch 32, one local epoch per round.
- **Loss:** binary cross-entropy with MI records weighted by #normal / #MI. That weight comes
  from the Step 2 totals, so both diagnoses count equally.

Preprocessing is fixed and identical everywhere: no statistics from any institution's data. The
same ECG is therefore the same input wherever it is held.

## Setting up in your IDE

These steps work in VS Code or PyCharm.

1. **Unzip and open the folder.** Unzip `granular_fl.zip` and open the `granular_fl` folder as the project.
2. **Add the ECG signals.** Put `signals_100hz.npz` (sent separately, 96 MB) into `data/`.
   - Or recreate it: `python step1_download.py` downloads the same 5,915 ECGs from PhysioNet
     (about 140 MB, 5–15 min). It is resumable.
3. **Create a virtual environment** in the IDE terminal, then select `.venv` as the
   interpreter:
   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   - **NVIDIA GPU:** install PyTorch with the CUDA command from pytorch.org instead.
   - **Apple silicon:** the GPU (MPS) is used automatically.
4. **Check the setup:**
   ```bash
   python check_setup.py --calibrate
   ```
   Expect every line to say `ok`. It also prints:
   - the device in use;
   - how long each script will take on your machine;
   - **a suggested `--clip` value.** Use that same value for every run.

VS Code: `.vscode/launch.json` has a ready run configuration for every step (Run and Debug panel).

## Running the steps

Run from the project folder. `--backend torch` (the default) uses the CNN. `--backend numpy` uses
a fast logistic model on median heartbeats, which is good for checking the pipeline in seconds.

| # | Command | Input | Output (in `results/<design>/torch_seed<s>/`) |
|---|---|---|---|
| 0 | `python check_setup.py --calibrate` | `data/` | checks, timing, suggested clip |
| 1 | `python step3_local_models.py --design realistic` | `data/` | `local_models.md/.csv`, `local_models/<k>.pt` |
| 2 | `python step2_5_federated.py --design realistic --clip <value>` | `data/` | `federated.md/.json`, `rounds.csv`, `global_model.pt/.npy` |
| 3 | `python step7_reference_shapley.py --design realistic` | the run from row 2 | `validation.md/.json`, `coalitions.csv` |
| 4 | `python run_all.py --seeds 0 1 2 --clip <value>` | `data/` | rows 1–3 for all 5 designs × 3 seeds, then `results/summary_torch.md` |
| 5 | `python summarize.py` | all finished runs | `results/summary_torch.md`, `results/summary_torch_cohorts.csv` |

`run_all.py` skips anything already finished, so you can stop it and start it again.

### Main inputs (command-line options)

| Option | Default | Meaning |
|---|---|---|
| `--design` | `realistic` | one of the five designs |
| `--seed` | 0 | initial model, batch order and DP noise; use 0, 1, 2 for repeats |
| `--rounds` | 30 | FedAvg rounds (R) |
| `--noise` | 5 | DP noise multiplier used in operation; 0 = no noise |
| `--noise-sweep` | `0,2,10` | extra privacy levels, measured from the same training run |
| `--clip` | 1.0 | per-record bound on the contribution measurement; **set from `check_setup.py --calibrate`** |
| `--min-institutions`, `--min-records` | 3, 30 | minimum cohort size: a cohort is measured only if ≥ 3 institutions each hold ≥ 30 of its training records |
| `--measure-every` | 1 | measure contributions every k-th round (less information shared) |
| `--device` | auto | `cuda`, `mps` or `cpu` |

### What the outputs contain

**`local_models.md`** (Step 3, local part). Each institution's CNN is trained on its own records
only, plus a pooled (centralised) reference.

- It gives AUROC on the institution's own test records and on all institutions' test records.
- It also gives AUROC, sensitivity and specificity per cohort.
- Use it to see what each institution's skewed data teaches on its own.

**`federated.md`** (Steps 2–5):

- **Step 2:** the noisy released 4 × 2 counts, each cohort's data share and MI rate, and the
  mean TVD (joint, demographic, diagnosis).
- **Step 4:**
  - *contribution share*: the cohort's share of the summed gradient alignment;
  - *pull* = contribution share ÷ data share (above 1 means more influence than its size suggests);
  - *gap* = contribution share − data share.
- **Step 5:** ε at δ = 1e-5 (record-level), and which cohorts the minimum cohort size withheld.
- **Global model:** test AUROC, sensitivity and specificity per cohort.
  - The released versions are noisy totals.
  - The "simulation-only" versions use all test records directly, for checking.
- **Noise sweep:** contribution shares at each privacy level.

**`rounds.csv`:** per round, the size of the global update, each cohort's contribution, and
validation AUROC every 5 rounds. Plot it to check that training converged.

**`validation.md`** (Step 7):

- the reference Shapley share of each cohort, with value = reduction in validation loss (an
  AUROC-based version is also shown);
- the estimate's error, ranking agreement and Kendall τ at each privacy level, next to the
  "data share alone" baseline;
- the validation loss and AUROC of all 16 coalitions.

**`summary_torch.md`** (all runs pooled):

- estimate accuracy by skew level and by privacy level;
- Spearman correlations of pull, reference pull, data share and MI rate with per-cohort
  sensitivity and specificity;
- a mean cohort table per design.

### Expected results

`results/` already holds every design × 3 seeds run with the fast numpy model on these data
(`results/summary_numpy.md`). That shows the format and gives rough reference values:

- **Accuracy:** global test AUROC is about 0.91. Per cohort it is 0.86 (OF) to 0.95 (YM).
- **Privacy:** ε ≈ 6.2 at noise multiplier 5 over 30 rounds.
- **Ranking:** the estimated contribution ranks cohorts like the reference Shapley values in
  11/15 runs at ε ≈ 6, and in 15/15 runs without noise.
- **Share error:** about 8.6 points, against 9.5 for data share alone.
- **Pull:** the estimated pull stays near 1 (0.83–1.05), while the reference pull ranges
  from −0.35 to 1.41. Younger women contribute almost nothing to the reference: their few MI
  cases add little beyond the other cohorts. The estimate under-states this.

The CNN is non-convex and learns more from the raw signal, so expect different numbers. That
also means seeds matter more. Its global test AUROC should be at least the numpy model's
(≈ 0.9). If it is far lower, check `rounds.csv` for convergence before anything else.

### Run time

`check_setup.py` prints estimates for your machine. Roughly, for one design and seed on a laptop
CPU:

| Script | Time |
|---|---|
| local models | a few minutes |
| federated run (30 rounds) | 5–15 min |
| reference Shapley (14 retrainings) | ~7× the federated run's training time |

The whole 5 × 3 grid is several hours on CPU and much faster on a GPU. To try it out first, run
`run_all.py --designs realistic --seeds 0`.

## Notes and limits

- **Simulation-only values.** Values labelled *simulation-only* or *oracle* use all records
  directly. They exist only to check the method; a real server could not compute them.
- **What the server sees.** Only secure-aggregation totals:
  - FedAvg updates;
  - the 4 × 2 counts;
  - TVDs;
  - per-cohort contribution scalars;
  - confusion counts.

  Each value except the updates carries its institution's share of Gaussian DP noise.
- **Privacy guarantee.** It is record-level; with one ECG per patient here, that is also
  patient-level.
- **Secure aggregation** is simulated with pairwise additive masks (Bonawitz et al.). Key
  agreement, dropouts and malicious participants are not simulated.
- **Step 4 measurement.** Each record's term is −∇L_i(w_start)·Δ. It is computed exactly with
  forward-mode autodiff (one extra forward pass), and clipped to ±clip·‖Δ‖. If your PyTorch
  build lacks forward-mode support for a layer, it falls back to finite differences and prints
  a warning.
- **Small test cohorts.** Younger women have only 12 MI cases in the test fold. Their released
  (noisy) sensitivity is unreliable, so use the simulation-only values to study it.
- **Step 6** covers secure-aggregation attacks, demographic inference from a leaked update, and
  dishonest or poisoning institutions. Membership inference and full gradient reconstruction
  of single ECGs are not implemented.
