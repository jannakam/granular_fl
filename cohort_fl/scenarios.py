"""
Scenarios: changes to the training data that hold the validation and test
records fixed, so every scenario is scored against the same yardstick.

Two kinds of skew, kept apart on purpose:

  institution skew   how cohorts and diagnoses are spread over institutions
                     (the partition designs from Step 1: controlled_even ...
                     controlled_severe). It does not change any cohort's own
                     data, so an ideal cohort contribution should NOT move.
  cohort MI skew     how common MI is inside each cohort (this module,
                     COHORT_MI_LEVELS). It changes what each cohort can teach,
                     so contribution SHOULD move, in a predictable direction.

Plus the planted-truth interventions used to validate the estimators:
label noise in one cohort, one cohort's MI cases removed, and a permutation
null in which cohort labels carry no information.
"""
import numpy as np

from .cohorts import COHORTS, N_COHORTS

# Target MI rate in each cohort's TRAINING records.  YM, OM, YF, OF.
# Reached by dropping MI records (rate too high) or normal records (too low).
COHORT_MI_LEVELS = {
    "natural":  None,                        # PTB-XL as selected: about 33%, 50%, 12%, 47%
    "even":     [0.25, 0.25, 0.25, 0.25],    # no MI skew between cohorts
    "moderate": [0.25, 0.40, 0.10, 0.20],    # women and younger patients have fewer MI cases
    "severe":   [0.25, 0.50, 0.03, 0.08],    # women's MI cases nearly absent from training
    "matched":  "matched",                   # size control: every cohort cut to the same number of MI
                                             #   and of normal records (the smallest cohort's), so only
                                             #   who the patients are differs between cohorts
}


def _copy(clients):
    return {k: {s: {f: v.copy() for f, v in d.items()} for s, d in c.items()} for k, c in clients.items()}


def _keep(split, mask):
    return {f: v[mask] for f, v in split.items()}


def cohort_mi_skew(clients, level, seed=0):
    """Subsample each cohort's training records, at every institution alike, to
    the target MI rate. Validation and test records are untouched."""
    rates = COHORT_MI_LEVELS[level]
    out = _copy(clients)
    if rates is None:
        return out
    if rates == "matched":
        return match_counts(out, seed)
    rng = np.random.default_rng([seed, 31337])
    for z, r in enumerate(rates):
        n_mi = sum(int(np.sum((c["train"]["cohort"] == z) & (c["train"]["y"] == 1))) for c in out.values())
        n_no = sum(int(np.sum((c["train"]["cohort"] == z) & (c["train"]["y"] == 0))) for c in out.values())
        if n_mi + n_no == 0:
            continue
        if n_mi / (n_mi + n_no) > r:          # too many MI: keep a fraction of them
            keep_frac, drop_label = (r * n_no / (1 - r)) / n_mi, 1
        else:                                  # too few MI: keep a fraction of the normals
            keep_frac, drop_label = (n_mi * (1 - r) / r) / n_no, 0
        for c in out.values():
            tr = c["train"]
            m = (tr["cohort"] == z) & (tr["y"] == drop_label)
            drop = m & (rng.random(len(m)) > keep_frac)
            c["train"] = _keep(tr, ~drop)
    return out


def match_counts(clients, seed=0):
    """Size control: subsample each cohort's training records, at random across
    institutions, to the same number of MI records and the same number of normal
    records as the smallest cohort has. Validation and test are untouched."""
    out = _copy(clients)
    target = train_table(out).min(0).astype(int)        # (normal, MI)
    rng = np.random.default_rng([seed, 2718])
    ids = sorted(out)
    keep = {k: np.ones(len(out[k]["train"]["y"]), bool) for k in ids}
    for z in range(N_COHORTS):
        for y in (0, 1):
            where = [(k, i) for k in ids
                     for i in np.where((out[k]["train"]["cohort"] == z) & (out[k]["train"]["y"] == y))[0]]
            for j in rng.permutation(len(where))[target[y]:]:     # drop all but target[y] of them
                k, i = where[j]
                keep[k][i] = False
    for k in ids:
        out[k]["train"] = _keep(out[k]["train"], keep[k])
    return out


def flip_labels(clients, cohort, frac, seed=0, institutions=None):
    """Planted truth / poisoning: flip the diagnosis of a fraction of one cohort's
    training records (at the given institutions, default all)."""
    out = _copy(clients)
    rng = np.random.default_rng([seed, 4242, cohort, int(frac * 1000)])
    for k, c in out.items():
        if institutions is not None and k not in institutions:
            continue
        tr = c["train"]
        m = (tr["cohort"] == cohort) & (rng.random(len(tr["y"])) < frac)
        tr["y"][m] = 1 - tr["y"][m]
    return out


def scramble_labels(clients, cohort, frac, seed=0):
    """Planted truth: pick a fraction of one cohort's training records and shuffle
    their diagnoses among themselves. The cohort keeps its MI rate and size but
    loses that fraction of its signal, so its contribution must fall. (Flipping
    labels would also change the MI rate, which can help or hurt on its own.)"""
    out = _copy(clients)
    rng = np.random.default_rng([seed, 5151, cohort, int(frac * 1000)])
    ids = sorted(out)
    pick = {k: np.where((out[k]["train"]["cohort"] == cohort) & (rng.random(len(out[k]["train"]["y"])) < frac))[0]
            for k in ids}
    ys = rng.permutation(np.concatenate([out[k]["train"]["y"][pick[k]] for k in ids]))
    i = 0
    for k in ids:
        n = len(pick[k])
        out[k]["train"]["y"][pick[k]] = ys[i:i + n]
        i += n
    return out


def drop_mi(clients, cohort):
    """Planted truth: remove one cohort's MI training records (keep its normals)."""
    out = _copy(clients)
    for c in out.values():
        tr = c["train"]
        c["train"] = _keep(tr, ~((tr["cohort"] == cohort) & (tr["y"] == 1)))
    return out


def shuffle_cohorts(clients, seed=0):
    """Permutation null: reassign the cohort labels of all training records at
    random across the whole federation (records stay at their institutions;
    cohort sizes unchanged). The 'cohorts' are then exchangeable random groups
    of patients, so any difference between their contributions is noise plus
    the effect of group size. Shuffling within each institution instead would
    keep institution effects (a 'cohort' concentrated at the cardiac centre
    would inherit its MI-heavy mix), so it is not a clean null."""
    out = _copy(clients)
    rng = np.random.default_rng([seed, 999])
    ids = sorted(out)
    lab = rng.permutation(np.concatenate([out[k]["train"]["cohort"] for k in ids]))
    i = 0
    for k in ids:
        n = len(out[k]["train"]["cohort"])
        out[k]["train"]["cohort"] = lab[i:i + n]
        i += n
    return out


def train_table(clients):
    """(4, 2) pooled training counts: cohort x (normal, MI)."""
    t = np.zeros((N_COHORTS, 2))
    for c in clients.values():
        tr = c["train"]
        for z in range(N_COHORTS):
            for y in (0, 1):
                t[z, y] += np.sum((tr["cohort"] == z) & (tr["y"] == y))
    return t


def describe(clients):
    t = train_table(clients)
    n = t.sum(1)
    return ", ".join(f"{COHORTS[z]} {int(n[z])} ({100 * t[z, 1] / max(n[z], 1):.0f}% MI)" for z in range(N_COHORTS))
