"""
Cohort contribution: the definition, its order-robust estimators and their
uncertainty.

DEFINITION
    v(S)     = E_seed[ L_V(w_0) - L_V(w_S) ]
               w_S = the federated model trained with the same institutions,
               protocol and hyperparameters, keeping only the training records
               of the cohorts in S; L_V = loss on a fixed validation set V.
    phi_c    = Shapley value of cohort c under v (the average, over all 4! = 24
               orders in which cohorts could be added, of the gain from adding c)
    share_c  = phi_c / sum_j phi_j
    pull_c   = share_c / data share_c     (data share = null baseline)

Shapley IS the average over orders, so it does not depend on training order.
The seed expectation removes initialisation and batch-order noise. Both are
estimated here with bootstrap intervals over seeds.

Utilities (V and L):
    loss      pooled validation loss (natural cohort mix) - main
    loss_bal  mean of the four cohorts' validation losses (each group counts equally)
    loss_<c>  one cohort's validation loss -> the 4 x 4 cross-contribution matrix
    auroc     pooled validation AUROC (secondary)

ESTIMATORS compared against the definition
    data share         null baseline
    grad_sum           Step 4 as on main: sum over rounds of each cohort's
                       -grad L_i(w_t) . Delta_t (noise-free here). Path-dependent:
                       early rounds have large updates and dominate.
    grad_round_avg     the same quantity with each round rescaled to unit L1
                       norm before summing, so every round counts equally.
    single_order       marginal gain of each cohort in one fixed order
                       (what you get if you add groups one at a time).

ALTERNATIVE VALUE (compared with Shapley, same retrained models)
    leave_one_out      v(all) - v(all without c): what is lost when only c is
                       removed. Needs 5 models instead of 16, but credits only
                       what no other cohort can replace, so cohorts that teach
                       overlapping things are all under-credited (and the
                       values do not add up to v(all)).
"""
from dataclasses import replace
from itertools import combinations, permutations
from math import factorial
import numpy as np
from scipy.stats import kendalltau

from .cohorts import COHORTS, N_COHORTS
from .data import pooled, restrict
from .metrics import auroc
from .protocol import fedavg_round, make_aggregator

ALL = tuple(range(N_COHORTS))
COALITIONS = [S for r in range(N_COHORTS + 1) for S in combinations(ALL, r)]
ORDERS = list(permutations(ALL))
UTILITIES = ["loss", "loss_bal", "auroc"] + [f"loss_{c}" for c in COHORTS]


# ------------------------------------------------------------------ training
def set_class_weight(backend, clients):
    y = np.concatenate([c["train"]["y"] for c in clients.values()])
    backend.pos_weight = round(float((y == 0).sum() / max((y == 1).sum(), 1)), 2)
    return backend.pos_weight


def init_model(backend, clients, seed):
    X = clients[min(clients)]["train"]["X"]
    return backend.init(seed, int(np.prod(X.shape[1:])))


def train_fedavg(cfg, train_sets, backend, seed, w=None, rounds=None, on_round=None):
    """FedAvg under secure aggregation (the protocol's own round). Returns final w."""
    c = replace(cfg, seed=seed)
    ids = sorted(train_sets)
    sa = make_aggregator(c, ids)
    if w is None:
        w = init_model(backend, {k: {"train": v} for k, v in train_sets.items()}, seed)
    for t in range(cfg.rounds if rounds is None else rounds):
        delta = fedavg_round(w, t, train_sets, backend, c, sa)
        if on_round is not None:
            on_round(t, w, delta)
        w = w + delta
    return w


def evaluate(backend, w, val):
    L = backend.losses(w, val["X"], val["y"])
    per = [float(L[val["cohort"] == z].mean()) if np.any(val["cohort"] == z) else np.nan for z in range(N_COHORTS)]
    out = {"loss": float(L.mean()), "loss_bal": float(np.nanmean(per)),
           "auroc": auroc(val["y"], backend.predict_proba(w, val["X"]))}
    out.update({f"loss_{COHORTS[z]}": per[z] for z in range(N_COHORTS)})
    return out


def coalition_table(cfg, clients, backend, seeds, log=print, perf=None, hospital=None, scope="federation"):
    """{S: {utility: array over seeds of v(S)}}, v relative to the untrained model.
    perf: optional dict, filled with {S: [per-seed per-cohort test metrics]} for the
    full model and the four leave-one-cohort-out models (len(S) >= 3).

    hospital: if set, only that institution's training data is cut down to the
    cohorts in S; every other institution keeps all its data. v is then relative
    to the federation trained without that hospital (S = empty), so the Shapley
    values split what this one hospital adds to the global model among its cohorts.
    scope="local": the hospital trains alone on its cohorts in S (no other
    hospitals); v relative to the untrained model, validated on the pooled
    validation set of all hospitals."""
    local = hospital is not None and scope == "local"
    from .protocol import oracle_eval
    val = pooled(clients, "val")
    test = pooled(clients, "test")
    raw = {S: [] for S in COALITIONS}
    for s in seeds:
        w0 = init_model(backend, clients, s)
        base = evaluate(backend, w0, val)
        if hospital is not None and not local:
            ts = {k: restrict(clients[k]["train"], ()) if k == hospital else clients[k]["train"] for k in clients}
            base = evaluate(backend, train_fedavg(cfg, ts, backend, s), val)
        for S in COALITIONS:
            if not S:
                ev = base
            else:
                ts = {k: restrict(clients[k]["train"], S) if hospital is None or k == hospital else clients[k]["train"]
                      for k in clients if not local or k == hospital}
                w = train_fedavg(cfg, ts, backend, s)
                ev = evaluate(backend, w, val)
                if perf is not None and len(S) >= N_COHORTS - 1:
                    perf.setdefault(S, []).append(oracle_eval(backend, w, test))
            raw[S].append({u: (ev[u] - base[u]) if u == "auroc" else (base[u] - ev[u]) for u in UTILITIES})
        log(f"  coalitions trained for seed {s}")
    return {S: {u: np.array([r[u] for r in rows]) for u in UTILITIES} for S, rows in raw.items()}


# ------------------------------------------------------------------ Shapley
def shapley(v):
    """v: {coalition tuple: value}. Exact Shapley over the 4 cohorts."""
    n, phi = N_COHORTS, np.zeros(N_COHORTS)
    for c in range(n):
        for S in COALITIONS:
            if c in S:
                continue
            Sc = tuple(sorted(S + (c,)))
            phi[c] += factorial(len(S)) * factorial(n - len(S) - 1) / factorial(n) * (v[Sc] - v[S])
    return phi


def leave_one_out(v):
    """v: {coalition tuple: value}. phi_c = v(all) - v(all without c)."""
    return np.array([v[ALL] - v[tuple(z for z in ALL if z != c)] for c in range(N_COHORTS)])


def loo_summary(table, utility="loss"):
    """Leave-one-out values on the seed-averaged v, plus per seed."""
    n_seeds = len(next(iter(table.values()))[utility])
    mean_v = {S: float(table[S][utility].mean()) for S in table}
    phi = leave_one_out(mean_v)
    per_seed = np.array([leave_one_out({S: float(table[S][utility][i]) for S in table}) for i in range(n_seeds)])
    return {"phi": phi, "share": share(phi), "phi_per_seed": per_seed,
            "share_per_seed": np.array([share(p) for p in per_seed]),
            "sum_over_v_all": float(phi.sum() / mean_v[ALL]) if mean_v[ALL] != 0 else float("nan")}


def order_marginals(v, order):
    """Marginal gain of each cohort when cohorts are added in this order."""
    m, S = np.zeros(N_COHORTS), ()
    for c in order:
        Sc = tuple(sorted(S + (c,)))
        m[c] = v[Sc] - v[S]
        S = Sc
    return m


def share(x):
    x = np.asarray(x, float)
    return x / x.sum() if x.sum() != 0 else np.full_like(x, np.nan)


def shapley_summary(table, utility="loss", n_boot=2000, seed=0):
    """Seed-averaged Shapley values and shares with 95% bootstrap intervals over seeds."""
    n_seeds = len(next(iter(table.values()))[utility])
    mean_v = {S: float(table[S][utility].mean()) for S in table}
    phi = shapley(mean_v)
    rng = np.random.default_rng(seed)
    boot_phi, boot_share = [], []
    for _ in range(n_boot if n_seeds > 1 else 0):
        idx = rng.integers(0, n_seeds, n_seeds)
        p = shapley({S: float(table[S][utility][idx].mean()) for S in table})
        boot_phi.append(p)
        boot_share.append(share(p))
    ci = lambda a: (np.percentile(a, 2.5, 0), np.percentile(a, 97.5, 0)) if len(a) else (phi * np.nan, phi * np.nan)
    per_seed = np.array([shapley({S: float(table[S][utility][i]) for S in table}) for i in range(n_seeds)])
    return {"phi": phi, "share": share(phi), "phi_ci": ci(np.array(boot_phi)), "share_ci": ci(np.array(boot_share)),
            "phi_per_seed": per_seed, "v": mean_v}


def cross_matrix(table):
    """M[c, d] = Shapley value of cohort c (row) for the loss on cohort d's validation records (column)."""
    return np.stack([shapley({S: float(table[S][f"loss_{COHORTS[d]}"].mean()) for S in table})
                     for d in range(N_COHORTS)], axis=1)


# ------------------------------------------------------------------ in-training estimators (Step 4 style)
def in_training_estimates(cfg, clients, backend, seeds, clip=None):
    """Noise-free Step 4 measurement on the full federation, two aggregations:
    grad_sum (as on main) and grad_round_avg (each round weighted equally)."""
    tr = pooled(clients, "train")
    ts = {k: clients[k]["train"] for k in clients}
    out = {"grad_sum": [], "grad_round_avg": []}
    for s in seeds:
        per_round = []

        def on_round(t, w, delta):
            d = -backend.directional(w, tr["X"], tr["y"], delta).astype(np.float64)
            if clip is not None:
                b = clip * float(np.linalg.norm(delta))
                d = np.clip(d, -b, b)
            c = np.zeros(N_COHORTS)
            np.add.at(c, tr["cohort"], d)
            per_round.append(c)

        train_fedavg(cfg, ts, backend, s, on_round=on_round)
        P = np.array(per_round)
        out["grad_sum"].append(share(P.sum(0)))
        scale = np.abs(P).sum(1, keepdims=True)                 # L1 per round: bounded, never divides by ~0
        ok = scale[:, 0] > 1e-12
        out["grad_round_avg"].append(share((P[ok] / scale[ok]).mean(0)))
    return {k: np.array(v) for k, v in out.items()}


def data_share(clients, hospital=None):
    n = np.zeros(N_COHORTS)
    for k, c in clients.items():
        if hospital is not None and k != hospital:
            continue
        n += np.bincount(c["train"]["cohort"], minlength=N_COHORTS)
    return n / n.sum()


# ------------------------------------------------------------------ comparisons
def agreement(est, ref):
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    return {"mae_pts": float(100 * np.mean(np.abs(est - ref))),
            "kendall_tau": float(kendalltau(est, ref)[0]),
            "same_ranking": bool(np.array_equal(np.argsort(-est), np.argsort(-ref)))}


def kendalls_w(rankings):
    """Kendall's coefficient of concordance for m rankings (rows) of n items: 1 = identical."""
    R = np.asarray(rankings, float)
    m, n = R.shape
    if m < 2:
        return float("nan")
    S = ((R.sum(0) - m * (n + 1) / 2) ** 2).sum()
    return float(12 * S / (m ** 2 * (n ** 3 - n)))


def ranks(x):
    """Rank 1 = largest contribution."""
    return (np.argsort(np.argsort(-np.asarray(x))) + 1).astype(float)


# ------------------------------------------------------------------ sequential training (order experiment)
def sequential_marginals(cfg, clients, backend, order, seed, rounds_per_stage):
    """Train in stages, adding one cohort per stage to the training pool, starting
    each stage from the previous model. Credit each cohort with the drop in
    pooled validation loss over its stage. This is what 'training order' does
    to a naive attribution."""
    val = pooled(clients, "val")
    w = init_model(backend, clients, seed)
    prev = evaluate(backend, w, val)["loss"]
    m, S = np.zeros(N_COHORTS), ()
    for c in order:
        S = tuple(sorted(S + (c,)))
        ts = {k: restrict(clients[k]["train"], S) for k in clients}
        w = train_fedavg(cfg, ts, backend, seed, w=w, rounds=rounds_per_stage)
        cur = evaluate(backend, w, val)["loss"]
        m[c] = prev - cur
        prev = cur
    return m


# ------------------------------------------------------------------ one-run approximations (no retraining)
def group_reconstruction(cfg, clients, backend, seed, log=print):
    """Approximate the group Shapley values from ONE federated training run,
    without retraining a model per coalition (group-level versions of the
    'one-round' (OR) and 'multi-round' (MR) reconstructions of Song et al. 2019).

    The main model is trained exactly as usual. In addition, in every round r
    each hospital k trains the current global model w_r once on each group g
    of its own records, and sends n_kg * D_kg together with n_kg under secure
    aggregation, so the server only learns the per-group totals summed over
    hospitals:  U_g = sum_k n_kg D_kg,  N_g = sum_k n_kg.  For a coalition S,
    D_S = sum_{g in S} U_g / sum_{g in S} N_g is what FedAvg would have done in
    round r had only the groups in S taken part.

    OR: per round, v_r(S) = L_V(w_r) - L_V(w_r + D_S); Shapley per round, summed over rounds.
    MR: one shadow model per coalition, w^S_{r+1} = w^S_r + D_S (updates computed at
        the global model); v(S) = L_V(w_0) - L_V(w^S_R), then exact Shapley.
    Cost: about one extra training run (each record is trained on once more per round)
    plus 16 validation passes per round, instead of 15 extra runs per seed."""
    c = replace(cfg, seed=seed)
    ids = sorted(clients)
    sa = make_aggregator(c, ids)
    sa_g = make_aggregator(c, ids)
    val = pooled(clients, "val")
    ts = {k: clients[k]["train"] for k in ids}
    w = init_model(backend, clients, seed)
    L0 = evaluate(backend, w, val)["loss"]
    shadow = {S: w.copy() for S in COALITIONS if S}
    phi_or = np.zeros(N_COHORTS)
    dim = w.size
    for t in range(cfg.rounds):
        msgs = []
        for k in ids:
            vec = np.zeros(N_COHORTS * dim + N_COHORTS)
            for g in range(N_COHORTS):
                s = restrict(ts[k], (g,))
                n = len(s["y"])
                if not n:
                    continue
                rng = np.random.default_rng([seed, t, k, 31, g])
                d = backend.train_local(w, s["X"], s["y"], cfg.local_epochs, cfg.lr, cfg.batch_size, rng) - w
                vec[g * dim:(g + 1) * dim] = n * d.astype(np.float64)
                vec[N_COHORTS * dim + g] = n
            msgs.append(sa_g.mask(k, vec, f"groups/{t}"))
        agg = sa_g.aggregate(msgs, f"groups/{t}")
        U = agg[:N_COHORTS * dim].reshape(N_COHORTS, dim)
        N = agg[N_COHORTS * dim:]
        Lw = evaluate(backend, w, val)["loss"]
        v_r = {(): 0.0}
        for S in shadow:
            if N[list(S)].sum() <= 0:
                v_r[S] = 0.0
                continue
            D = (U[list(S)].sum(0) / N[list(S)].sum()).astype(np.float32)
            v_r[S] = Lw - evaluate(backend, w + D, val)["loss"]
            shadow[S] = shadow[S] + D
        phi_or += shapley(v_r)
        w = w + fedavg_round(w, t, ts, backend, c, sa)
    v_mr = {(): 0.0}
    v_mr.update({S: L0 - evaluate(backend, shadow[S], val)["loss"] for S in shadow})
    log(f"  group reconstruction done for seed {seed}")
    return {"or": phi_or, "mr": shapley(v_mr), "v_mr": v_mr}


def permutation_sampling(v, n_perm, rng, truncate=0.0):
    """Monte Carlo Shapley from a table of coalition values: average marginal gains over
    n_perm random orders. Counts the distinct non-empty coalitions it had to train.
    truncate > 0: stop an order once the remaining gain is below truncate * v(all) (TMC)."""
    phi, used = np.zeros(N_COHORTS), set()
    for _ in range(n_perm):
        order = rng.permutation(N_COHORTS)
        S, prev = (), v[()]
        for c in order:
            if truncate > 0 and abs(v[ALL] - prev) < truncate * abs(v[ALL]):
                break
            S = tuple(sorted(S + (int(c),)))
            used.add(S)
            phi[c] += v[S] - prev
            prev = v[S]
    return phi / n_perm, len(used)
