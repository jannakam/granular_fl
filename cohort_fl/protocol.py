"""
Steps 2-5 of the methodology, run as a federated simulation.

    Step 2  measure demographic and label skew (4 x 2 counts, data share, MI rate, TVD)
    Step 3  train the federated baseline (FedAvg; local training at each institution)
    Step 4  estimate each cohort's contribution by gradient alignment with the global update
    Step 5  privacy: secure aggregation of everything sent, distributed differential
            privacy noise, minimum cohort size, and measuring only every k rounds

Institutions and server run in one process, but the server only ever receives
secure-aggregation totals: every value an institution sends goes through
`Institution.send` (its share of the DP noise, then pairwise masking). Values
computed with full data access are marked `oracle` and exist only so the
simulation can be checked; a real server could not compute them.

Noise sweep: training never depends on the noise added to measurements, so a
single training run can release its measurements at several noise levels at
once (`noise_sweep`). Each level is accounted separately, as if it were the
only one released. The operational level (`noise`) sets the class weight.
"""
from dataclasses import dataclass, field, asdict
import time
import numpy as np

from .cohorts import COHORTS, N_COHORTS
from .data import pooled
from .metrics import auroc, rate
from .privacy import Accountant, local_noise
from .secagg import Aborted, SecureAggregator
from .skew import institution_tvds


@dataclass
class Config:
    design: str = "realistic"
    backend: str = "numpy"
    seed: int = 0
    rounds: int = 30                 # R, FedAvg rounds
    local_epochs: int = 1            # local passes over each institution's data per round
    lr: float = 0.05
    batch_size: int = 64
    noise: float = 5.0               # DP noise multiplier used in operation (0 = none)
    noise_sweep: list = field(default_factory=list)   # extra levels released in parallel (simulation)
    delta: float = 1e-5              # DP delta
    clip: float = 1.0                # per-record bound on |grad L_i . (delta / |delta|)|
    min_institutions: int = 3        # minimum cohort size: a cohort is measured only if at least
    min_records: int = 30            #   this many institutions each hold this many of its records
    tvd_min_records: int = 100       # public lower bound on institution size (TVD sensitivity)
    update_clip: float = 0.0         # mitigation (Step 6 A7): clip each institution's update to this L2 norm
    update_noise: float = 0.0        #   and add distributed Gaussian noise z * update_clip to the sum (institution-
                                     #   level DP on the updates); with either > 0, updates are equally weighted
                                     #   so the record count n_k is no longer sent. 0 / 0 = protocol as on main.
    secagg_threshold: int = 0        # Shamir threshold t of the double-masking secure aggregation
                                     #   (0 = floor(2K/3) + 1, i.e. 5 of 6 institutions)
    double_mask: bool = True         # False = pairwise masks only (the protocol before double masking)
    dropout: float = 0.0             # probability that an institution drops out of a FedAvg round after the
                                     #   key-sharing round (honest dropouts; measurements are always complete)
    measure_every: int = 1           # Step 4 measured every k-th round
    monitor_every: int = 5           # oracle validation AUROC printed every k rounds (0 = never)

    def levels(self):
        return [self.noise] + [z for z in self.noise_sweep if z != self.noise]


# ================================================================ institution side
class Institution:
    def __init__(self, cid, data, backend, cfg, sa, n_clients):
        self.cid, self.d, self.b, self.cfg, self.sa, self.K = cid, data, backend, cfg, sa, n_clients
        self._rngs = {}

    def _noise_rng(self, z):
        if z not in self._rngs:
            self._rngs[z] = np.random.default_rng([self.cfg.seed, 7919, self.cid, int(round(z * 1000))])
        return self._rngs[z]

    def send(self, tag, vec, sensitivity, z):
        """Add this institution's share of the DP noise, then mask for secure aggregation."""
        vec = np.asarray(vec, np.float64)
        noisy = vec + local_noise(self._noise_rng(z), vec.shape, sensitivity, z, self.K)
        return self.sa.mask(self.cid, noisy, tag)

    def _counts(self, split="train"):
        s = self.d[split]
        return np.array([[np.sum((s["cohort"] == z) & (s["y"] == y)) for y in (0, 1)]
                         for z in range(N_COHORTS)], float)

    # ---- Step 5: minimum cohort size
    def presence_bits(self):
        return (self._counts().sum(1) >= self.cfg.min_records).astype(float)

    # ---- Step 2
    def counts(self, released):
        c = np.zeros((N_COHORTS, 2))
        c[released] = self._counts()[released]
        return c

    def tvds(self, pooled_counts, released):
        return institution_tvds(self.counts(released)[released], pooled_counts[released])

    # ---- Step 4
    def contributions(self, w_start, delta, released):
        """Per cohort: sum over its training records of -grad L_i(w_start) . delta,
        each record's term clipped to +-clip*|delta| (bounds the DP sensitivity)."""
        tr = self.d["train"]
        keep = np.isin(tr["cohort"], released)
        c = np.zeros(N_COHORTS)
        if keep.any():
            bound = self.cfg.clip * float(np.linalg.norm(delta))
            d = self.b.directional(w_start, tr["X"][keep], tr["y"][keep], delta)
            np.add.at(c, tr["cohort"][keep], np.clip(-d.astype(np.float64), -bound, bound))
        return c

    # ---- per-cohort sensitivity / specificity of the final model (used in Step 7)
    def confusion(self, w, released, thr=0.5):
        te = self.d["test"]
        conf = np.zeros((N_COHORTS, 4))
        if len(te["y"]):
            p = self.b.predict_proba(w, te["X"]) >= thr
            for z in released:
                m, yy = te["cohort"] == z, te["y"] == 1
                conf[z] = [np.sum(m & p & yy), np.sum(m & ~p & yy), np.sum(m & ~p & ~yy), np.sum(m & p & ~yy)]
        return conf                                     # TP FN TN FP


# ================================================================ shared training step
def fedavg_round(w, t, train_sets, backend, cfg, sa):
    """One FedAvg round under secure aggregation: each institution trains the
    global model locally and sends its masked, size-weighted update. Used
    unchanged for every reference-Shapley retraining in Step 7.

    With cfg.dropout > 0, each institution independently fails to send its
    masked update with that probability; the double-masking protocol recovers
    the survivors' sum. If fewer than t survive, the round aborts and the
    global model is left unchanged."""
    msgs = []
    dp = cfg.update_clip > 0 or cfg.update_noise > 0
    for k in sa.ids:
        if cfg.dropout > 0 and np.random.default_rng([cfg.seed, t, k, 4242]).random() < cfg.dropout:
            msgs.append(None)
            continue
        s = train_sets[k]
        n = len(s["y"])
        if n:
            rng = np.random.default_rng([cfg.seed, t, k])
            dk = backend.train_local(w, s["X"], s["y"], cfg.local_epochs, cfg.lr, cfg.batch_size, rng) - w
        else:
            dk = np.zeros_like(w)
        if dp:
            msgs.append(sa.mask(k, np.concatenate([dp_update(dk, cfg, t, k, len(sa.ids)), [1.0 if n else 0.0]]),
                                f"update/{t}"))
            continue
        msgs.append(sa.mask(k, np.concatenate([n * dk.astype(np.float64), [n]]), f"update/{t}"))
    try:
        agg = sa.aggregate(msgs, f"update/{t}")
    except Aborted:
        return np.zeros_like(w)
    return (agg[:-1] / agg[-1]).astype(np.float32) if agg[-1] > 0 else np.zeros_like(w)


def dp_update(dk, cfg, t, k, n_clients):
    """Institution side of the A7 mitigation: clip the update to L2 norm update_clip
    and add this institution's share of the Gaussian noise, N(0, (z C)^2 / K).
    Institution-level DP: the summed update has sensitivity C to one whole
    institution's data, and carries noise z C in total."""
    d = dk.astype(np.float64)
    if cfg.update_clip > 0:
        d = d * min(1.0, cfg.update_clip / (float(np.linalg.norm(d)) + 1e-12))
    if cfg.update_noise > 0:
        rng = np.random.default_rng([cfg.seed, t, k, 777])
        d = d + local_noise(rng, d.shape, cfg.update_clip, cfg.update_noise, n_clients)
    return d


def make_aggregator(cfg, ids):
    return SecureAggregator(ids, seed=cfg.seed + 1, threshold=cfg.secagg_threshold or None,
                            double_mask=cfg.double_mask)


def oracle_eval(backend, w, split_data):
    """Simulation-only: loss, AUROC and per-cohort metrics on pooled records."""
    p = backend.predict_proba(w, split_data["X"])
    L = backend.losses(w, split_data["X"], split_data["y"])
    y, co = split_data["y"], split_data["cohort"]
    per = {}
    for z, cn in enumerate(COHORTS):
        m = co == z
        yy, pp = y[m], p[m] >= 0.5
        per[cn] = {"n": int(m.sum()), "n_MI": int(yy.sum()), "loss": float(L[m].mean()) if m.any() else float("nan"),
                   "auroc": auroc(yy, p[m]),
                   "sensitivity": rate(np.sum(pp & (yy == 1)), np.sum(~pp & (yy == 1))),
                   "specificity": rate(np.sum(~pp & (yy == 0)), np.sum(pp & (yy == 0)))}
    return {"loss": float(L.mean()), "auroc": auroc(y, p), "cohorts": per}


# ================================================================ server
def run_protocol(cfg, clients, backend, log=print, institution_cls=None):
    """institution_cls: optional {institution id: Institution subclass}, used by
    step6_attacks.py to plant a dishonest institution. Default: all honest."""
    ids = sorted(clients)
    K, levels, main = len(ids), cfg.levels(), cfg.noise
    sa = make_aggregator(cfg, ids)
    acct = {z: Accountant() for z in levels}
    inst = {k: (institution_cls or {}).get(k, Institution)(k, clients[k], backend, cfg, sa, K) for k in ids}

    def release(tag, fn, sensitivity, shape=None):
        """Every institution sends fn(institution); the server sees one noisy total per level."""
        vecs = {k: np.asarray(fn(inst[k]), np.float64) for k in ids}
        out = {}
        for z in levels:
            acct[z].add(tag, z)
            t = f"{tag}@{z}"
            out[z] = sa.aggregate([inst[k].send(t, vecs[k], sensitivity, z) for k in ids], t, shape)
        return out

    # ---------------- Step 5 (gate): minimum cohort size, decided before anything is released
    bits = sa.aggregate([sa.mask(k, inst[k].presence_bits(), "presence") for k in ids], "presence")
    released = [z for z in range(N_COHORTS) if bits[z] >= cfg.min_institutions - 1e-9]
    suppressed = [COHORTS[z] for z in range(N_COHORTS) if z not in released]
    log(f"[Step 5] cohorts measured: {[COHORTS[z] for z in released]}"
        + (f"; withheld (minimum cohort size): {suppressed}" if suppressed else ""))
    if not released:
        raise RuntimeError("no cohort meets the minimum cohort size; lower --min-records or --min-institutions")

    # ---------------- Step 2: demographic and label skew
    counts = {z: np.maximum(c, 0) for z, c in
              release("counts", lambda i: i.counts(released), 1.0, (N_COHORTS, 2)).items()}
    pooled_counts = counts[main]                       # returned to institutions for the TVD
    tvd_sens = np.sqrt(3) / cfg.tvd_min_records
    tvds = {z: v / K for z, v in release("tvd", lambda i: i.tvds(pooled_counts, released), tvd_sens).items()}
    step2 = {}
    for z in levels:
        c = counts[z]
        n_c = c.sum(1)
        share = np.full(N_COHORTS, np.nan)
        share[released] = n_c[released] / n_c[released].sum()
        mi = np.where(n_c > 0, c[:, 1] / np.maximum(n_c, 1e-9), np.nan)
        step2[z] = {"counts": c.tolist(), "data_share": share.tolist(), "mi_rate": mi.tolist(),
                    "tvd_joint": float(tvds[z][0]), "tvd_demographic": float(tvds[z][1]),
                    "tvd_diagnosis": float(tvds[z][2])}
    pos_weight = round(float(pooled_counts[released, 0].sum() / max(pooled_counts[released, 1].sum(), 1)), 1)
    backend.pos_weight = pos_weight
    s2 = step2[main]
    log(f"[Step 2] data share {_fmt(s2['data_share'], released)} | MI rate {_fmt(s2['mi_rate'], released)}")
    log(f"[Step 2] mean TVD: joint {s2['tvd_joint']:.3f}, demographic {s2['tvd_demographic']:.3f}, "
        f"diagnosis {s2['tvd_diagnosis']:.3f} | class weight on MI = {pos_weight}")

    # ---------------- Step 3: FedAvg, with Step 4 measured during training
    dim = clients[ids[0]]["train"]["X"].reshape(len(clients[ids[0]]["train"]["X"]), -1).shape[1]
    w = backend.init(cfg.seed, dim)
    w0 = w.copy()
    train_sets = {k: clients[k]["train"] for k in ids}
    val = pooled(clients, "val")
    contrib = {z: np.zeros(N_COHORTS) for z in levels}
    rounds_log, t0 = [], time.time()
    for t in range(cfg.rounds):
        w_start = w
        delta = fedavg_round(w, t, train_sets, backend, cfg, sa)        # local training + secure sum
        w = w + delta                                                     # global update
        row = {"round": t + 1, "step_norm": float(np.linalg.norm(delta))}
        if t % cfg.measure_every == 0:                                    # Step 4
            sens = cfg.clip * float(np.linalg.norm(delta))
            rel = release(f"contribution/{t}", lambda i: i.contributions(w_start, delta, released), sens)
            for z in levels:
                contrib[z] += rel[z]
            row.update({f"contribution_{COHORTS[z]}": float(rel[main][z]) for z in released})
        if cfg.monitor_every and ((t + 1) % cfg.monitor_every == 0 or t + 1 == cfg.rounds):
            ev = oracle_eval(backend, w, val)
            row.update({"oracle_val_loss": ev["loss"], "oracle_val_auroc": ev["auroc"]})
            el = time.time() - t0
            log(f"[Step 3] round {t + 1}/{cfg.rounds}  val AUROC {ev['auroc']:.3f}  val loss {ev['loss']:.4f}  "
                f"({el:.0f}s elapsed, ~{el / (t + 1) * (cfg.rounds - t - 1):.0f}s left)")
        rounds_log.append(row)

    # ---------------- per-cohort sensitivity / specificity, released (for Step 7)
    conf = {z: np.maximum(c, 0) for z, c in
            release("evaluation", lambda i: i.confusion(w, released), 1.0, (N_COHORTS, 4)).items()}

    # ---------------- assemble per noise level
    per_level = {}
    for z in levels:
        share = np.array(step2[z]["data_share"])
        cshare = np.full(N_COHORTS, np.nan)
        cshare[released] = contrib[z][released] / contrib[z][released].sum()
        perf = {COHORTS[c]: {"sensitivity": rate(conf[z][c, 0], conf[z][c, 1]),
                             "specificity": rate(conf[z][c, 2], conf[z][c, 3])} for c in released}
        per_level[_key(z)] = {
            "noise": z, "epsilon": acct[z].epsilon(cfg.delta) if z > 0 else float("inf"),
            "n_releases": len(acct[z].releases),
            "step2": step2[z],
            "step4": {"contribution_total": contrib[z].tolist(), "contribution_share": cshare.tolist(),
                      "pull": (cshare / share).tolist(), "gap": (cshare - share).tolist()},
            "released_performance": perf}
    m = per_level[_key(main)]
    log(f"[Step 4] contribution share {_fmt(m['step4']['contribution_share'], released)} "
        f"| pull {_fmt(m['step4']['pull'], released, pct=False)}")
    log(f"[Step 5] epsilon = {m['epsilon']:.2f} at delta = {cfg.delta} ({m['n_releases']} noisy releases)")

    res = {"config": asdict(cfg), "cohorts": COHORTS,
           "released": [COHORTS[z] for z in released], "suppressed": suppressed,
           "pos_weight": pos_weight, "main_noise": main, "levels": per_level,
           "oracle_test": oracle_eval(backend, w, pooled(clients, "test")),
           "rounds": rounds_log, "server_messages": len(sa.log),
           "secagg": {"threshold": sa.t, "double_mask": sa.double, **sa.stats},
           "train_seconds": time.time() - t0}
    return res, w, w0


def _key(z):
    return f"{float(z):g}"


def _fmt(v, idx, pct=True):
    return ", ".join(f"{COHORTS[z]} {100 * v[z]:.1f}%" if pct else f"{COHORTS[z]} {v[z]:.2f}" for z in idx)
