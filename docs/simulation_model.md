# Simulation model

A map of every moving part in the federated simulation, what each party sees, how cohort
contribution is defined and validated, and how the secure aggregation is attacked.

## 1. The parts and how they connect

```mermaid
flowchart LR
    subgraph DATA["Step 1 · data (offline)"]
        PTB["PTB-XL: 5,915 ECGs<br/>2,315 MI / 3,600 normal"] --> COH["4 cohorts<br/>YM · OM · YF · OF<br/>(sex × age, split at 55)"]
        COH --> PART["Partition design<br/>(institution skew)<br/>realistic · even · mild · moderate · severe"]
        COH --> MISKEW["Cohort MI skew<br/>natural · even · moderate · severe<br/>(scenarios.py)"]
    end

    PART --> I1 & I2 & I6
    MISKEW --> I1 & I2 & I6

    subgraph INST["6 institutions (each holds its own records)"]
        I1["Institution 1<br/>local training<br/>+ contribution scalars<br/>+ DP noise share"]
        I2["Institution 2<br/>…"]
        I6["Institution 6<br/>…"]
    end

    I1 & I2 & I6 -- "masked vectors only" --> SA["Secure aggregation<br/>double masking: pairwise + self masks,<br/>Shamir shares, dropout recovery<br/>(secagg.py)"]
    SA --> SRV["Server<br/>sees totals only"]
    SRV -- "global model w(t+1)" --> I1 & I2 & I6
    SRV --> OUT["Released per run<br/>data share · MI rate · TVD<br/>contribution share · pull<br/>per-cohort sensitivity / specificity · ε"]

    subgraph CHECK["Simulation-only checks (full data access)"]
        REF["Reference Shapley<br/>retrain 16 cohort coalitions × seeds<br/>(contribution.py)"]
        VAL["Estimator validation<br/>planted truth · permutation null"]
        ATK["Step 6 attacks<br/>collusion · dropout lie · inference<br/>dishonest / poisoning institution"]
    end
    OUT -. compared with .-> REF
    REF --> VAL
    SA -. attacked by .-> ATK
```

## 2. One FedAvg round

```mermaid
sequenceDiagram
    participant S as Server
    participant K as Institution k (×6)
    S->>K: global model w_t
    K->>K: 1 local epoch of AdamW / SGD on own records → Δ_k
    K->>S: mask( n_k·Δ_k , n_k )
    S->>S: sum of masked vectors → Σ n_k·Δ_k / Σ n_k = Δ_t ; w_{t+1} = w_t + Δ_t
    S->>K: Δ_t (needed for Step 4)
    K->>K: per cohort c: Σ_i∈c clip( −∇L_i(w_t)·Δ_t ) + Gaussian noise share
    K->>S: mask( 4 contribution scalars )
    S->>S: sum → per-cohort contribution for round t (noisy total only)
```

Before round 1, each institution also sends masked presence bits (minimum cohort size gate),
its noisy 4 × 2 cohort × diagnosis counts, and its noisy TVDs. After the last round it sends
noisy per-cohort confusion counts.

## 3. Every message, its protection, and what an honest server learns

| Message | When | Protection | Honest server learns |
|---|---|---|---|
| Presence bits (cohort has ≥ 30 records here) | once | secure aggregation | how many institutions pass, per cohort |
| 4 × 2 counts | once | secure aggregation + DP noise | noisy pooled counts → data share, MI rate |
| TVD to pooled mix | once | secure aggregation + DP noise | noisy mean TVD |
| Model update n_k·Δ_k and n_k | every round | secure aggregation **only, no DP noise** | the averaged update |
| Per-cohort contribution scalars | every measured round | secure aggregation + DP noise, per-record clip | noisy per-cohort totals |
| Per-cohort confusion counts | once | secure aggregation + DP noise | noisy sensitivity / specificity |

The updates are the weak point: they carry no DP noise, so anything that breaks the masking
exposes an institution's update exactly, and the record count n_k travels with it.

## 4. The moving parts and their settings

| Part | Setting | Where |
|---|---|---|
| Institutions | K = 6 | `step1_partition.py` |
| Institution skew | mean joint TVD 0.05 / 0.20 / 0.35 / 0.50, or the realistic hospital mix | `step1_partition.py` |
| Demographic scenarios | balanced / moderate / severe (specialised institutions such as a women's hospital) | `step1_partition.py` (`demo_*`) |
| Institution order | parallel FedAvg (order-free), sequential, staggered joining | `cohort_fl/ordering.py` |
| Cohort MI skew | target MI rate per cohort in training data (natural, even, moderate, severe) | `cohort_fl/scenarios.py` |
| Model | 1-D ResNet CNN, ~310k parameters (torch); logistic on median beats (numpy) | `cohort_fl/model.py`, `backends.py` |
| Training | FedAvg, R = 30 rounds, 1 local epoch, weighted BCE (MI weight = #normal / #MI) | `protocol.py` |
| Randomness | seed → initial model, batch order, dropout, DP noise | `--seed`, `--seeds` |
| Secure aggregation | double masking (Bonawitz et al. 2017): X25519 pairwise keys, self mask, Shamir t-of-K shares, consistency check, dropout recovery; t = floor(2K/3)+1 = 5 (`--threshold`); `Config.dropout` for honest dropouts | `secagg.py`; attacks in `secagg_dropout.py` |
| Differential privacy | Gaussian, noise multiplier z (default 5), split across institutions, RDP accounting | `privacy.py` |
| Contribution, in training | gradient alignment −∇L_i·Δ, clipped, summed per cohort | `protocol.py` (Step 4) |
| Contribution, definition | seed-averaged cohort Shapley on validation loss | `contribution.py` |

## 5. Contribution: definition and validation

**Definition.** For a set S of cohorts, v(S) is the drop in validation loss of the federated
model trained (same institutions, protocol and hyperparameters) on the records of S only,
averaged over seeds. A cohort's contribution is its Shapley value φ_c under v. Its share is
φ_c / Σφ, and its **pull** is share ÷ data share. Data share is the null baseline: what each
cohort would get if every record were equally useful.

**Training order.** The Shapley value is the average of a cohort's marginal gain over all 24
orders in which the cohorts could be added, so it cannot depend on order. A single-order
attribution can: `exp_contribution.py` reports the spread over the 24 orders and over
sequential training, next to Shapley's spread over seeds.

Two different orders matter. *Institution order* only matters when training is not fully
parallel (sequential or staggered), and `exp_institution_order.py` measures it per scenario.
*Group order* matters whenever contribution is credited one group at a time, and Shapley removes it.

**Leave-one-out** (same 16 models): φ_c = v(all) − v(all without c). It needs only 5 of the
16 models, but credits only what no other cohort can replace, so overlapping cohorts are all
under-credited and the values do not add up to v(all). `exp_contribution.py` reports it next to
Shapley; `summarize_loo.py` recomputes both from the `coalitions.csv` of runs that predate it.

**Size control** (`--cohort-mi matched`): every cohort's training records cut, at random across
institutions, to the smallest cohort's MI and normal counts (YF's). A cohort whose share stays low
here is low because of who its patients are, not how many MI cases it has.

**Per-cohort performance**: `exp_contribution.py` also stores test AUROC, sensitivity and
specificity per cohort for the full model and for each model trained without one cohort, and
`report_walkthrough.py` follows one cohort (default YF) through data → model → contribution →
size control → privacy.

**Validation** (`exp_validate_estimator.py`):

| Check | Known answer |
|---|---|
| P1 flip 0 / 20 / 40% of one cohort's labels | its contribution falls each time |
| P2 remove one cohort's MI cases | its share falls below half |
| P3 shuffle cohort labels (permutation null) | pulls stay near 1; a real cohort's pull is significant only if it lies outside the null |

**Two kinds of skew.** Institution skew moves records between institutions without changing
any cohort's data, so an ideal contribution measure should not move with it; when it does, it
is measuring FedAvg's non-IID dynamics. Cohort MI skew changes what each cohort can teach, so
contribution should move with it.

## 6. Threat model and attacks (Step 6)

| # | Bad actor | Assumption broken | What happens | Mitigation |
|---|---|---|---|---|
| A1 | Server + c colluding institutions | non-collusion | learns the sum of the K − c honest updates; at c = K − 1 reads the victim's update exactly. DP on measurements weakens to z·√((K − c)/K) | DP noise on updates too; require a minimum number of honest parties; trusted hardware |
| A2 | Server abusing dropout recovery | honest server | dropout lie: pairwise-only masking reads the victim with **no** collusion; double masking needs c ≥ t. Split view: succeeds iff K + c ≥ 2t. Isolation (declare honest institutions dropped): the server learns sums of max(1, t − c) honest updates under any masking, so c ≥ t − 1 exposes the victim | choose t with K + c < 2t; DP on updates |
| A3 | Server with a leaked update | — (consequence of A1 / A2) | infers the institution's MI rate closely and its cohort mix when skewed; record count is sent in clear | DP on updates; hide n_k (fixed-size weighting) |
| A4 | Dishonest institution | honest institutions | inflates one cohort's contribution share; a lie inside the clip bound is undetectable | verify against retraining Shapley; zero-knowledge proofs of correct computation; robust aggregation of the scalars |
| A5 | Poisoning institution | honest data | the cohort whose labels were flipped loses contribution and accuracy: the demographic group is blamed for one institution's behaviour | report per institution × cohort under DP; anomaly checks on updates |
| A6 | Anyone holding the released global model | — (no collusion needed) | loss-threshold membership inference: was this patient's ECG in training? Scored per cohort, since small cohorts (YF with MI) are memorised more | DP on updates (A7); record-level DP-SGD; fewer rounds |
| A8 | Honest dropouts | — | rounds abort when fewer than t survive; reports aborted rounds, AUROC and crypto overhead | lower t (trades security) |
| A7 | (mitigation, not an attack) | — | clip every update to norm C and add distributed Gaussian noise z·C to the sum (institution-level DP-FedAvg), equal weights so n_k is not sent; re-runs A3 on the noisy leaked update and A6 on the final model, and reports the AUROC cost per cohort | — |

`python step6_attacks.py --only A6 A7 ...` runs just these two (output folder suffix `_A6A7`).

## 7. Files

| Purpose | Script | Output |
|---|---|---|
| Contribution definition, cross-contribution, group order, estimators | `exp_contribution.py` | `results/contribution/…/contribution.md` |
| Institution order per scenario | `exp_institution_order.py` | `results/institution_order/…/institution_order.md` |
| Estimator validation | `exp_validate_estimator.py` | `results/validation/…/validation_suite.md` |
| Attacks | `step6_attacks.py` | `results/attacks/…/attacks.md` |
| Synthetic stand-in data (numpy backend only) | `--synthetic` on any of the three | same folders, suffix `-synthetic` |

The original pipeline (`step1` … `step7`, `run_all.py`, `summarize.py`) is unchanged, apart
from an optional hook in `run_protocol` that lets Step 6 plant a dishonest institution.
