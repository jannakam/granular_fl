# First results on the real PTB-XL ECGs (fast model)

Data: the 5,915 PTB-XL ECGs from Step 1, downloaded from PhysioNet's copy on AWS
(`python step1_download.py --mirror aws`). Model: the fast logistic model on median heartbeats
(`--backend numpy`), 30 FedAvg rounds, DP noise off, natural MI rates. The CNN has **not** been run
yet: on a 4-core CPU one CNN federated run takes about 90 minutes, and these experiments need
dozens of runs. Commands for the CNN are at the end.

Scenarios, as Janna defined them (Step 1 designs `demo_*`):

| Scenario | Institutions | Mean demographic TVD |
|---|---|---|
| balanced | every institution has the same age/sex mix | 0.01 |
| moderate | every institution has all four groups, in somewhat different amounts | 0.16 |
| severe | women's hospital, men's/veterans' hospital, geriatric centre, young adults' clinic, cardiac centre, community clinic | 0.47 |

## 1. Institution order barely moves the model with this model

Twelve institution orders per mode (each institution trains last twice), two seeds.

| Scenario | Training | Test AUROC over orders | Widest per-group AUROC range | Shapley share range, YF |
|---|---|---|---|---|
| balanced | parallel FedAvg (order-free) | 0.911 | — | 2.3% |
| balanced | sequential | 0.921 | YM 0.972–0.973 | 7.5–7.8% |
| balanced | staggered joining | 0.911–0.912 | YM 0.942–0.944 | 2.1–2.7% |
| severe | parallel FedAvg (order-free) | 0.911 | — | 2.1% |
| severe | sequential | 0.921 | YM 0.971–0.973 | 6.9–7.4% |
| severe | staggered joining | 0.910–0.911 | YM 0.940–0.945 | 1.0–3.0% |

Severe skew widens the spread a little, most under staggered joining (YF Shapley share 1–3%),
but no order changes any group's AUROC by more than 0.005. Even with 5 local epochs and 10
rounds, which lets each institution pull the model further its own way, the spread stays
under 0.008. The fast model is convex, so every order reaches nearly the same optimum. The
CNN is not convex, and that is where institution order could matter; it must be checked on
the CNN.

## 2. Group order moves the contribution estimate enormously

Adding the four groups one at a time and crediting each with the loss reduction it brings:

| Scenario | Older men's share, lowest to highest over the 24 orders | Older women | Ranking agreement (Kendall's W) | Shapley share OM / OF (order-free) |
|---|---|---|---|---|
| balanced | 9.1% – 92.5% | 7.8% – 88.0% | 0.41 | 35.8% / 34.4% |
| moderate | 9.5% – 93.0% | 7.0% – 90.2% | 0.46 | 37.1% / 34.7% |
| severe | 9.5% – 88.6% | 4.7% – 88.2% | 0.40 | 37.5% / 34.9% |

Whichever group goes first collects most of the easy improvement. That is very likely the
training-order effect seen earlier. Shapley averages over all 24 orders, so its result does not
depend on order, and it barely changes between scenarios.

## 3. Younger women contribute almost nothing beyond the other groups

| Group | Data share | Shapley share (severe) | Pull | Permutation-null p |
|---|---|---|---|---|
| YM | 21.6% | 25.5% | 1.18 | 0.048 |
| OM | 30.2% | 37.5% | 1.24 | 0.048 |
| YF | 18.0% | 2.1% | 0.12 | 0.048 |
| OF | 30.2% | 34.9% | 1.16 | 0.048 |

All four pulls lie outside the null (20 shuffles; 0.048 is the smallest p-value 20 shuffles can
give). YF has only 126 MI cases, and what they teach the model is largely covered by the other
groups. The same pattern holds in every scenario (YF share 1.5–2.3%).

The Step 4 estimate on main ranks the groups correctly (Kendall τ = 1) but stays close to data
share (YF 15.9%), so it understates this effect. Planted-truth checks pass for Shapley and Step 4.

## 4. Next: the CNN

On a machine with a GPU, or overnight on a CPU:

```bash
python step1_download.py --mirror aws          # or without --mirror if physionet.org works
python step1_partition.py
python exp_institution_order.py --backend torch --orders 6 --seeds 0 --no-shapley   # institution order
python exp_contribution.py --backend torch --design demo_severe --seeds 0 1 2       # contribution
python step6_attacks.py --backend torch --design demo_severe --clip <value>
```

`check_setup.py` here (PyTorch 2.15, CPU) reported that the same seed does not give exactly the
same CNN (difference 3e-3) and a `nan` suggested clip. Run `python check_setup.py --calibrate` on
your machine first; if those persist, they need fixing before CNN results can be trusted.
