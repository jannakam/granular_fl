"""
Synthetic stand-in for the PTB-XL data, for developing and testing the pipeline
without the ECG files, and as a planted-truth environment.

It produces the same cohort x diagnosis x split counts as the real Step 1
selection (5,915 records, 2,315 MI) and the same partition designs, but each
record is a feature vector (the numpy backend's input format) drawn from a
known model:

    x = mu_cohort + y * (a_shared * u_shared + a_sex[s] * u_sex[s] + a_age[g] * u_age[g]) + noise

mu_cohort      demographic covariate shift (each cohort looks a bit different)
u_shared       MI signature common to everyone
u_sex, u_age   MI signature parts specific to sex and to age band, so a
               cohort's data teaches the model partly about everyone and partly
               about its own group (older women help younger women more than
               they help younger men, and so on)

Only the numpy backend can use it: the CNN needs raw signals.

    clients = load_synthetic("realistic", seed=0)
"""
import os
import sys
import numpy as np
import pandas as pd

from .cohorts import COHORTS, N_COHORTS

# records per (cohort, label) cell, as in the real Step 1 selection (README)
CELL_COUNTS = {(0, 0): 900, (0, 1): 389,     # YM
               (1, 0): 900, (1, 1): 900,     # OM
               (2, 0): 900, (2, 1): 126,     # YF
               (3, 0): 900, (3, 1): 900}     # OF
SPLIT_P = {"train": 0.8, "val": 0.1, "test": 0.1}

DIM = 120
SIGNAL = {"shared": 1.0, "sex": (0.9, 0.9), "age": (0.7, 0.7)}  # (male, female), (young, old); noise sd 1
COVARIATE_SHIFT = 1.0   # length of each cohort's mean shift

_CACHE = {}


def _unit(rng, d):
    v = rng.normal(size=d)
    return v / np.linalg.norm(v)


def make_records(seed=0, dim=DIM, signal=SIGNAL):
    """(records DataFrame, features float32 (N, dim + 1)) with a bias column last."""
    rng = np.random.default_rng([seed, 2024])
    u_shared = _unit(rng, dim)
    u_sex = [_unit(rng, dim) for _ in range(2)]
    u_age = [_unit(rng, dim) for _ in range(2)]
    mu = [COVARIATE_SHIFT * _unit(rng, dim) for _ in range(N_COHORTS)]
    rows, feats, eid = [], [], 0
    for (z, y), n in CELL_COUNTS.items():
        sex, old = (0 if z in (0, 1) else 1), (1 if z in (1, 3) else 0)
        split = rng.permutation(np.repeat(list(SPLIT_P), [int(round(n * p)) for p in SPLIT_P.values()])[:n])
        if len(split) < n:
            split = np.concatenate([split, ["train"] * (n - len(split))])
        sig = signal["shared"] * u_shared + signal["sex"][sex] * u_sex[sex] + signal["age"][old] * u_age[old]
        X = mu[z] + y * sig + rng.normal(size=(n, dim))
        for i in range(n):
            eid += 1
            rows.append({"ecg_id": eid, "patient_id": eid, "cohort": z, "label": y, "split": split[i]})
        feats.append(X)
    rec = pd.DataFrame(rows)
    F = np.vstack(feats).astype(np.float32)
    F = np.hstack([F, np.ones((len(F), 1), np.float32)])
    return rec, F


def _partition(rec, design, seed):
    """Institution of every record, using the real Step 1 partition code."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if here not in sys.path:
        sys.path.insert(0, here)
    import step1_partition as p1
    rng = np.random.default_rng(42 + seed)
    pat = rec[["patient_id", "cohort", "label", "split"]]
    if design == "realistic":
        return p1.realistic(pat, rng)
    if design in p1.DEMOGRAPHIC:
        return p1.demographic(pat, p1.DEMOGRAPHIC[design], np.random.default_rng(1042 + seed))
    if design in p1.RANDOM:
        return p1.random_split(pat, np.random.default_rng(2042 + seed),
                               "women" if design == "random_one_skewed" else None)
    designs = p1.controlled(pat, rng, p1.TARGETS, draws=600, min_inst=3, min_train=40, min_size=150)
    return designs[design][0]


def load_synthetic(design, seed=0):
    """Same structure as data.load_design: {institution: {split: {X, y, cohort, ecg_id}}}."""
    key = (design, seed)
    if key not in _CACHE:
        rec, F = make_records(seed)
        client = _partition(rec, design, seed)
        out = {}
        for k in sorted(np.unique(client)):
            out[int(k)] = {}
            for s in SPLIT_P:
                m = (client == k) & (rec.split.values == s)
                out[int(k)][s] = {"X": F[m], "y": rec.label.to_numpy(np.float32)[m],
                                  "cohort": rec.cohort.to_numpy(np.int64)[m],
                                  "ecg_id": rec.ecg_id.to_numpy()[m]}
        _CACHE[key] = out
    return {k: {s: dict(v) for s, v in c.items()} for k, c in _CACHE[key].items()}
