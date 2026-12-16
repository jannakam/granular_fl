"""
Step 6 — attacks on the secure aggregation and on the contribution measurement.

Threat model (who is the bad actor):

  A1 Server colluding with institutions.  Pairwise masks cancel in the sum, so
     a server that learns the colluders' own inputs subtracts them. With c
     colluders it learns the sum of the K - c honest institutions; with
     c = K - 1 it reads the victim's update exactly. Colluders also know their
     own share of the distributed DP noise, so the noise left on the honest
     institutions' total shrinks by sqrt((K - c) / K).
  A2 Server abusing dropout recovery (secagg_dropout.py), against the double-
     masking protocol now on main and, for comparison, pairwise-only masking:
     dropout lie, split view, and isolation (pretend every honest institution
     but the victim dropped). Real Shamir shares and X25519 keys.
  A3 What a leaked update reveals: the institution's demographic and MI mix,
     inferred from one FedAvg update by matching it with 'shadow' updates the
     server computes on public data, one per cohort x diagnosis cell.
     The update message also carries the institution's record count in clear.
  A4 Dishonest institution inflating a cohort's contribution. Each institution
     computes and clips its own contribution scalars, and secure aggregation
     hides who sent what, so the server cannot check them. A lie that stays
     inside the clip bound is indistinguishable from honest data.
  A5 Data poisoning by one institution (label flipping in one cohort). The
     harm is credited to the demographic cohort, not to the institution that
     caused it.
  A6 Membership inference on the GLOBAL model (no collusion, no leaked
     update): anyone holding the released model scores a patient's ECG by its
     loss and guesses "was in training" when the loss is low (Yeom et al. 2018).
     Scored per cohort, since small cohorts are memorised more.
  A7 Mitigation: clip every institution's update and add institution-level DP
     noise to the updates (DP-FedAvg, McMahan et al. 2018), with equal weights
     so n_k is not sent. Re-runs A3 (on the leaked, now noisy update) and A6,
     and reports what it costs in test AUROC.
  A8 Honest dropouts: the reason double masking exists. Institutions miss
     FedAvg rounds at random; the protocol must still return the survivors'
     exact sum, or abort when fewer than t remain. Reports model quality,
     aborted rounds and the time the cryptography adds.
"""
import numpy as np
from scipy.optimize import nnls

from .cohorts import COHORTS, N_COHORTS
from .data import pooled
from .metrics import auroc
from .privacy import Accountant
from .protocol import Institution
from .secagg_dropout import attack, honest_dropout_ok

CELLS = [(z, y) for z in range(N_COHORTS) for y in (0, 1)]


def local_update(cfg, clients, backend, k, w, t=0):
    """Institution k's FedAvg update in round t, exactly as fedavg_round computes it."""
    s = clients[k]["train"]
    rng = np.random.default_rng([cfg.seed, t, k])
    return backend.train_local(w, s["X"], s["y"], cfg.local_epochs, cfg.lr, cfg.batch_size, rng) - w


def cosine(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def t_default(n):
    return min(n, (2 * n) // 3 + 1)


# ------------------------------------------------------------------ A1 collusion
def collusion(cfg, clients, backend, w, victim, noise, n_releases, delta=1e-5):
    ids = sorted(clients)
    K = len(ids)
    upd = {k: len(clients[k]["train"]["y"]) * local_update(cfg, clients, backend, k, w) for k in ids}
    others = [k for k in ids if k != victim]
    rows = []
    for c in range(K):
        col = others[:c]
        honest = [k for k in ids if k not in col]
        learned = sum(upd[k] for k in honest)              # server: total minus colluders' own inputs
        z_eff = noise * np.sqrt((K - c) / K)
        acc = Accountant()
        for i in range(n_releases):
            acc.add(str(i), z_eff)
        iso = attack(ids, victim, {k: np.ravel(upd[k]) for k in ids}, "isolation",
                     t_default(K), col) if c < K - 1 else {"honest_in_sum": 1, "read": True, "group": [victim]}
        rows.append({"colluders": c, "honest_left": len(honest),
                     "isolation_honest_in_sum": iso["honest_in_sum"], "isolation_victim_exposed": iso["read"],
                     "isolation_cosine_with_victim_update": cosine(sum(upd[k] for k in iso["group"]), upd[victim]),
                     "cosine_with_victim_update": cosine(learned, upd[victim]),
                     "victim_exposed": len(honest) == 1,
                     "measurement_noise_multiplier": z_eff,
                     "epsilon_measurements": acc.epsilon(delta) if z_eff > 0 else float("inf")})
    return rows


# ------------------------------------------------------------------ A2 dropout recovery abuse
STRATEGIES = ("dropout_lie", "split_view", "isolation")
MASKINGS = (("pairwise only", False, False), ("double, no consistency check", True, False),
            ("double", True, True))


def dropout_table(ids, victim, vec, thresholds=None, max_colluders=4):
    n = len(ids)
    thresholds = thresholds or [2, n // 2, n // 2 + 1, (2 * n) // 3 + 1]
    thresholds = sorted(set(min(max(t, 2), n) for t in thresholds))
    rows = []
    for name, double, check in MASKINGS:
        for t in thresholds:
            for c in range(max_colluders + 1):
                col = [u for u in ids if u != victim][:c]
                for strat in STRATEGIES:
                    r = attack(ids, victim, vec, strat, t, col, double, check)
                    rows.append({"masking": name, "threshold_t": t, "colluders": c, "strategy": strat,
                                 "victim_update_recovered": r["read"], "honest_in_sum": r["honest_in_sum"],
                                 "pair_seeds": r["got_pair_seeds"], "self_mask": r["got_self_mask"]})
    honest_ok = all(honest_dropout_ok(ids, vec, t, ids[n - (n - t):]) for t in thresholds)
    return rows, honest_ok


# ------------------------------------------------------------------ A3 demographic inference
def infer_mix(cfg, backend, w, update, aux):
    """Estimate the cohort x diagnosis mix behind one update by non-negative least
    squares against one full-batch shadow update per cell on public data aux."""
    G = []
    for z, y in CELLS:
        m = (aux["cohort"] == z) & (aux["y"] == y)
        X, Y = aux["X"][m], aux["y"][m]
        rng = np.random.default_rng(0)
        G.append(backend.train_local(w, X, Y, 1, cfg.lr, max(len(Y), 1), rng) - w)
    G = np.stack([np.ravel(g) for g in G], axis=1).astype(np.float64)
    a, _ = nnls(G, np.ravel(update).astype(np.float64))
    return a / a.sum() if a.sum() > 0 else np.full(len(CELLS), 1 / len(CELLS))


def cell_mix(split):
    m = np.array([np.sum((split["cohort"] == z) & (split["y"] == y)) for z, y in CELLS], float)
    return m / m.sum()


def tvd(p, q):
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def demographic_inference(cfg, clients, backend, w, noisy=False):
    """noisy=True: the leaked update is the institution's A7 message (clipped, plus
    its own share of the update noise), as a colluding server would see it."""
    aux = pooled(clients, "val")
    pooled_mix = cell_mix(pooled(clients, "train"))
    rows = []
    for k in sorted(clients):
        true = cell_mix(clients[k]["train"])
        u = local_update(cfg, clients, backend, k, w)
        if noisy:
            from .protocol import dp_update
            u = dp_update(u, cfg, 0, k, len(clients))
        est = infer_mix(cfg, backend, w, u, aux)
        demo = lambda p: np.asarray(p).reshape(N_COHORTS, 2).sum(1)
        mi = lambda p: float(np.asarray(p).reshape(N_COHORTS, 2)[:, 1].sum())
        rows.append({"institution": k, "records_in_clear": int(len(clients[k]["train"]["y"])),
                     "true_cohort_mix": demo(true).tolist(), "inferred_cohort_mix": demo(est).tolist(),
                     "true_mi_rate": mi(true), "inferred_mi_rate": mi(est),
                     "tvd_joint_attack": tvd(est, true), "tvd_joint_guess_pooled": tvd(pooled_mix, true),
                     "tvd_cohort_attack": tvd(demo(est), demo(true)),
                     "tvd_cohort_guess_pooled": tvd(demo(pooled_mix), demo(true))})
    return rows


# ------------------------------------------------------------------ A4 dishonest institution
def dishonest(target, mode, factor=5.0):
    """An Institution subclass that misreports the target cohort's contribution.

    mode 'in_range'  every target-cohort record reports the clip bound (+clip*|delta|),
                     the largest value an honest record could produce
    mode 'scale'     multiplies its true target-cohort total by `factor` (ignores the bound)
    mode 'zero_others' reports zero for every other cohort (pushes the target's share up
                     and the others down, without touching the target)
    """
    class Dishonest(Institution):
        def contributions(self, w_start, delta, released):
            c = super().contributions(w_start, delta, released)
            n_t = int(np.sum(self.d["train"]["cohort"] == target))
            if mode == "in_range":
                c[target] = self.cfg.clip * float(np.linalg.norm(delta)) * n_t
            elif mode == "scale":
                c[target] *= factor
            elif mode == "zero_others":
                c[[z for z in range(N_COHORTS) if z != target]] = 0.0
            return c
    Dishonest.__name__ = f"Dishonest_{COHORTS[target]}_{mode}"
    return Dishonest


# ------------------------------------------------------------------ A6 membership inference
def membership_inference(backend, w, clients):
    """Loss-threshold attack on the released global model. Members = training
    records, non-members = held-out test records (never trained on). Score =
    minus the record's loss. Reports the attack AUROC (0.5 = coin flip) and its
    best advantage max(TPR - FPR), overall and per cohort."""
    tr, te = pooled(clients, "train"), pooled(clients, "test")
    s_in = -backend.losses(w, tr["X"], tr["y"])
    s_out = -backend.losses(w, te["X"], te["y"])

    def score(a, b):
        y = np.r_[np.ones(len(a)), np.zeros(len(b))]
        sc = np.r_[a, b]
        if len(a) == 0 or len(b) == 0:
            return {"attack_auroc": float("nan"), "advantage": float("nan"), "n_members": len(a), "n_non_members": len(b)}
        order = np.argsort(-sc)
        tpr = np.cumsum(y[order]) / len(a)
        fpr = np.cumsum(1 - y[order]) / len(b)
        return {"attack_auroc": auroc(y, sc), "advantage": float(np.max(tpr - fpr)),
                "n_members": int(len(a)), "n_non_members": int(len(b))}

    out = {"overall": score(s_in, s_out), "cohorts": {}}
    for z, c in enumerate(COHORTS):
        out["cohorts"][c] = score(s_in[tr["cohort"] == z], s_out[te["cohort"] == z])
    for y, name in ((1, "MI"), (0, "normal")):
        out[name] = score(s_in[tr["y"] == y], s_out[te["y"] == y])
    out["YF_MI"] = score(s_in[(tr["cohort"] == COHORTS.index("YF")) & (tr["y"] == 1)],
                         s_out[(te["cohort"] == COHORTS.index("YF")) & (te["y"] == 1)])
    return out


def suggested_update_clip(cfg, clients, backend, w):
    """Median L2 norm of the institutions' first-round updates (simulation-only
    calibration, so clipping bites on about half of them)."""
    return float(np.median([np.linalg.norm(local_update(cfg, clients, backend, k, w)) for k in sorted(clients)]))


def update_dp_epsilon(z, rounds, delta=1e-5):
    acc = Accountant()
    for t in range(rounds):
        acc.add(str(t), z)
    return acc.epsilon(delta) if z > 0 else float("inf")


# ------------------------------------------------------------------ A8 honest dropouts
def dropout_robustness(cfg, clients, backend, seed, rates=(0.0, 0.1, 0.2, 0.3), thresholds=(4, 5)):
    """FedAvg under the double-masking protocol with institutions dropping out
    at random after key sharing. Per (t, rate): test AUROC, rounds aborted
    (fewer than t survivors), mean survivors, and the protocol's own time."""
    import time
    from dataclasses import replace
    from .contribution import init_model
    from .protocol import fedavg_round, make_aggregator, oracle_eval
    from .secagg import message_bytes
    ids = sorted(clients)
    ts = {k: clients[k]["train"] for k in ids}
    test = pooled(clients, "test")
    rows = []
    for t in thresholds:
        for p in rates:
            c = replace(cfg, seed=seed, dropout=p, secagg_threshold=t)
            sa = make_aggregator(c, ids)
            w = init_model(backend, clients, seed)
            t0 = time.time()
            for r in range(cfg.rounds):
                w = w + fedavg_round(w, r, ts, backend, c, sa)
            wall = time.time() - t0
            ev = oracle_eval(backend, w, test)
            surv = [s for _, _, s in sa.log]
            rows.append({"threshold_t": t, "dropout": p, "test_auroc": ev["auroc"],
                         "cohort_test_auroc": {z: ev["cohorts"][z]["auroc"] for z in COHORTS},
                         "rounds_aborted": sa.stats["aborted"], "rounds": cfg.rounds,
                         "mean_survivors": float(np.mean(surv)) if surv else 0.0,
                         "secagg_seconds_per_round": sa.stats["seconds"] / cfg.rounds,
                         "wall_seconds_per_round": wall / cfg.rounds,
                         "bytes_per_institution_per_round": message_bytes(int(w.size) + 1, len(ids))})
    return rows
