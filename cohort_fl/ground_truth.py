"""
Step 7 — reference Shapley values by retraining on every combination of cohorts.

Each of the 2^4 = 16 coalitions S of cohorts is trained with exactly the
protocol's FedAvg setup (same institutions, initial model, seeds, class weight
and secure aggregation), keeping only S's training records. The value of a
coalition is how much it improves the global model on all institutions'
validation records:

    v_loss(S)  = L_val(w0) - L_val(w_S)          (main; same loss the model trains on)
    v_auroc(S) = AUROC_val(w_S) - AUROC_val(w0)  (secondary)

    Shapley value of cohort c:
    phi_c = sum over S without c of  |S|! (4 - |S| - 1)! / 4!  * [v(S + c) - v(S)]

The empty coalition is the untrained model; the full coalition is the
protocol's own final model (retrained only with verify_full=True).
"""
from itertools import combinations
from math import factorial
import time
import numpy as np
from scipy.stats import kendalltau

from .cohorts import COHORTS, N_COHORTS
from .data import pooled, restrict
from .metrics import auroc
from .protocol import fedavg_round
from .secagg import SecureAggregator

ALL = tuple(range(N_COHORTS))
COALITIONS = [S for r in range(N_COHORTS + 1) for S in combinations(ALL, r)]


def _evaluate(backend, w, val):
    L = backend.losses(w, val["X"], val["y"])
    p = backend.predict_proba(w, val["X"])
    per = [float(L[val["cohort"] == z].mean()) if np.any(val["cohort"] == z) else float("nan")
           for z in range(N_COHORTS)]
    return {"val_loss": float(L.mean()), "val_auroc": auroc(val["y"], p), "val_loss_cohort": per}


def coalition_values(cfg, clients, backend, pos_weight, w_full=None, verify_full=False, log=print):
    backend.pos_weight = pos_weight
    ids = sorted(clients)
    sa = SecureAggregator(ids, seed=cfg.seed + 1)
    first = clients[ids[0]]["train"]["X"]
    w0 = backend.init(cfg.seed, first.reshape(len(first), -1).shape[1])
    val = pooled(clients, "val")
    out, t0, n_trained = {}, time.time(), 0
    todo = [S for S in COALITIONS if S and not (S == ALL and w_full is not None and not verify_full)]
    for S in COALITIONS:
        name = "+".join(COHORTS[z] for z in S) or "(none)"
        if not S:
            w = w0
        elif S == ALL and w_full is not None and not verify_full:
            w = w_full
        else:
            ts = {k: restrict(clients[k]["train"], S) for k in ids}
            w = w0.copy()
            for t in range(cfg.rounds):
                w = w + fedavg_round(w, t, ts, backend, cfg, sa)
            n_trained += 1
            if S == ALL and w_full is not None:
                diff = float(np.max(np.abs(w - w_full)))
                log(f"[Step 7] full-coalition retrain vs protocol model: max |difference| = {diff:.2e}")
        out[S] = _evaluate(backend, w, val)
        el = time.time() - t0
        eta = el / max(n_trained, 1) * (len(todo) - n_trained) if n_trained else float("nan")
        log(f"[Step 7] coalition {name:<12} val loss {out[S]['val_loss']:.4f}  val AUROC {out[S]['val_auroc']:.3f}"
            + (f"   ({n_trained}/{len(todo)} trained, ~{eta / 60:.0f} min left)" if S and n_trained else ""))
    return out


def shapley(values, key="val_loss"):
    n = N_COHORTS
    if key == "val_loss":
        v = {S: values[()][key] - values[S][key] for S in values}
    else:
        v = {S: values[S][key] - values[()][key] for S in values}
    phi = np.zeros(n)
    for c in range(n):
        for S in values:
            if c in S:
                continue
            Sc = tuple(sorted(S + (c,)))
            phi[c] += factorial(len(S)) * factorial(n - len(S) - 1) / factorial(n) * (v[Sc] - v[S])
    return phi


def _share(x, idx):
    x = np.asarray(x, float)[idx]
    return x / x.sum()


def _rank(a, b):
    return {"same_order": bool(np.array_equal(np.argsort(-a), np.argsort(-b))),
            "kendall_tau": float(kendalltau(a, b)[0]) if len(a) > 1 else float("nan")}


def compare(fed, values):
    """Compare the protocol's contribution shares (every noise level) with the reference."""
    rel = [COHORTS.index(c) for c in fed["released"]]
    phi = shapley(values, "val_loss")
    phi_auc = shapley(values, "val_auroc")
    ref = _share(phi, rel)
    out = {"released": fed["released"], "shapley_loss": phi.tolist(), "shapley_auroc": phi_auc.tolist(),
           "shapley_share": dict(zip(fed["released"], ref.tolist())),
           "shapley_auroc_share": dict(zip(fed["released"], _share(phi_auc, rel).tolist())), "levels": {}}
    for key, L in fed["levels"].items():
        est = np.array(L["step4"]["contribution_share"])[rel]
        data = np.array(L["step2"]["data_share"])[rel]
        out["levels"][key] = {
            "noise": L["noise"], "epsilon": L["epsilon"],
            "estimate_vs_shapley": {**_rank(est, ref), "mean_abs_error": float(np.mean(np.abs(est - ref)))},
            "data_share_vs_shapley": {**_rank(data, ref), "mean_abs_error": float(np.mean(np.abs(data - ref)))}}
    return out
