# First results on synthetic stand-in data

These numbers come from `python run_redesign.py --backend numpy --synthetic --seeds 0 1 2`
(about 15 minutes on 4 CPU cores). The data are **synthetic** feature vectors with the same
cohort × diagnosis × split counts and partitions as the PTB-XL selection, and the model is the
fast logistic backend. They show that the pipeline works and what each output means. They are
**not** findings about ECGs: rerun on PTB-XL with the CNN before reporting anything.

## Training order changes a one-at-a-time attribution, not Shapley

Realistic design, natural MI rates. Share of the total validation-loss reduction credited to each
cohort when cohorts are added one at a time, over all 24 orders, using the same trained models:

| Cohort | Shapley share | Single-order min | Single-order max |
|---|---|---|---|
| YM | 33.6% | 13.2% | 56.8% |
| OM | 6.5% | −12.6% | 54.3% |
| YF | 17.4% | 3.9% | 49.4% |
| OF | 42.4% | 18.5% | 80.5% |

Rankings agree poorly across orders (Kendall's W 0.42; 0.10 when the model is actually trained
in stages). Shapley is the average over all 24 orders, so it has no order to depend on.

Order matters less as the cohort MI skew grows. Kendall's W across orders, averaged over the
five partition designs: 0.07 (even MI), 0.26 (natural), 0.57 (moderate), 0.76 (severe). When
the groups really differ, every order tells the same story; when they are similar, the order
decides the story. On real ECGs this pattern needs checking: it depends on how different the
cohorts' MI signatures are.

## Institution skew moves contribution, though it does not change any cohort's data

Same records and natural MI rates, different partition designs. Shapley values (validation-loss
units):

| Design | YM | OM | YF | OF |
|---|---|---|---|---|
| controlled_even | 0.057 | 0.049 | 0.027 | 0.080 |
| controlled_severe | 0.081 | 0.038 | 0.013 | 0.078 |
| realistic | 0.067 | 0.013 | 0.035 | 0.084 |

An ideal optimiser would give identical rows. The differences come from FedAvg's non-IID
training dynamics, so they should be reported as such, not as demographic effects.

## Validation

| Check | Shapley (definition) | Step 4 gradient alignment (as on main) | Per-round normalised |
|---|---|---|---|
| P1 scrambling a cohort's labels lowers its contribution (4 MI levels) | 4 / 4 | 4 / 4 | 4 / 4 |
| P2 removing a cohort's MI cases halves its share | 4 / 4 | 2 / 4 | 0 / 4 |

Under the permutation null (cohort labels shuffled), small random groups get a pull above 1
because of diminishing returns, up to 1.6 for the smallest group. That is why a cohort's pull
is tested against the null and not against 1.

## Attacks (realistic design)

- **A1 collusion.** With 5 of 6 institutions colluding, the server reads the women's hospital's
  update exactly; the updates carry no DP noise. ε on the measurements rises from 6.2 to 17.5.
- **A2 dropout lie.** With pairwise-only masking, the server reads the victim's update with no
  collusion at any threshold. Double masking blocks it unless threshold t = 2 (split view).
- **A3 inference from one leaked update.** MI rate recovered within 3 points at every
  institution (e.g. 63.2% true vs 66.3% inferred at the cardiac centre); cohort mix recovered
  better than a pooled guess at the skewed institutions (1, 2, 6), not at the general hospitals.
- **A4 dishonest institution.** One private clinic reporting the clip bound for its younger-women
  records moves YF's share from 10.8% to 28.9%, with every value inside the allowed range.
- **A5 poisoning.** One institution flipping half its older-men labels cuts OM's contribution
  from 36.9% to 9.6% and OM test AUROC from 0.82 to 0.75. The group gets the blame.
