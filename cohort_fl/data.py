"""
Load one partition design as per-institution arrays.

Preprocessing is fixed and identical at every institution (it uses no
statistics from any dataset): signals in millivolts, each lead's median
subtracted per recording to remove baseline offset. So the same ECG becomes
the same input wherever it is held, and the only differences between
institutions are which patients they hold.

    clients = load_design("realistic", backend)
    clients[k]["train"] -> {"X": model input, "y": float32 0/1,
                            "cohort": int 0..3, "ecg_id": int}
"""
import os
import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")
_CACHE = {}


def load_signals(data_dir="data"):
    """(records DataFrame, X float32 (N, 1000, 12) mV), rows aligned."""
    key = os.path.abspath(data_dir)
    if key not in _CACHE:
        rec = pd.read_csv(os.path.join(data_dir, "records.csv"))
        z = np.load(os.path.join(data_dir, "signals_100hz.npz"))
        pos = {e: i for i, e in enumerate(z["ecg_id"])}
        X = z["X"][[pos[e] for e in rec.ecg_id]].astype(np.float32) / 1000.0   # microvolts -> mV
        X -= np.median(X, axis=1, keepdims=True)                              # baseline offset
        _CACHE[key] = (rec, X)
    return _CACHE[key]


def load_design(design, backend, data_dir="data"):
    rec, X = load_signals(data_dir)
    a = pd.read_csv(os.path.join(data_dir, "partitions", design, "assignment.csv"))
    client = rec.ecg_id.map(dict(zip(a.ecg_id, a.client_id)))
    if client.isna().any():
        raise ValueError(f"{int(client.isna().sum())} records have no institution in {design}")
    feats = backend.prepare(X)                      # once for all records
    out = {}
    for k in sorted(client.unique()):
        out[int(k)] = {}
        for s in SPLITS:
            m = ((client == k) & (rec.split == s)).to_numpy()
            out[int(k)][s] = {"X": feats[m], "y": rec.label.to_numpy(np.float32)[m],
                              "cohort": rec.cohort.to_numpy(np.int64)[m],
                              "ecg_id": rec.ecg_id.to_numpy()[m]}
    return out


def restrict(split, cohorts):
    """Records of a split that belong to the given cohorts."""
    keep = np.isin(split["cohort"], list(cohorts))
    return {k: v[keep] for k, v in split.items()}


def pooled(clients, split):
    """All institutions' records of one split, concatenated (simulation-only evaluation)."""
    keys = clients[next(iter(clients))][split].keys()
    return {k: np.concatenate([clients[c][split][k] for c in sorted(clients)]) for k in keys}
