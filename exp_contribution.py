"""
CONTRIBUTION STUDY — the redesigned Step 4 / Step 7.

    python exp_contribution.py --design controlled_even --cohort-mi moderate --seeds 0 1 2 3 4
    python exp_contribution.py --backend numpy --synthetic --design realistic      # seconds, no data needed

For one partition design (institution skew) and one cohort MI level (cohort
skew) it computes, with DP noise off:

  1. The definition: seed-averaged cohort Shapley values on validation loss,
     with 95% bootstrap intervals over seeds, their shares and pull
     (share / data share). Also on the cohort-balanced validation loss and
     on AUROC.
  2. The 4 x 4 cross-contribution matrix: how much cohort c's training data
     reduces the validation loss of cohort d.
  3. Training-order sensitivity: the marginal gain of each cohort in each of
     the 24 orders (same retrained models), its spread, and Kendall's W of the
     rankings across orders; versus Shapley's spread across seeds.
     With --sequential, also trains the model in stages (one cohort added per
     stage, every order) and credits each stage's loss drop.
  4. Leave-one-out (v(all) - v(all without c)) on the same models, next to
     Shapley, and per-cohort test AUROC / sensitivity / specificity of the full
     model and of each model trained without one cohort.
  5. The cheap in-training estimates (Step 4 gradient alignment, summed as on
     main and averaged per round) and data share, scored against the definition.

Outputs  results/contribution/<design>__mi-<level>/<backend>[-synthetic]/
           contribution.json, contribution.md, coalitions.csv
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl.cli import DESIGNS, add_data_source, backend_config, load_clients, make_backend
from cohort_fl.cohorts import COHORTS, N_COHORTS
from cohort_fl import contribution as C
from cohort_fl.scenarios import COHORT_MI_LEVELS, cohort_mi_skew, describe


def pct(x):
    return f"{100 * x:.1f}%"


def ci_pct(lo, hi):
    return f"[{100 * lo:.1f}, {100 * hi:.1f}]"


def _perf_mean(rows):
    """Seed-average of oracle_eval outputs: overall AUROC and per-cohort metrics."""
    out = {"auroc": float(np.mean([r["auroc"] for r in rows])), "loss": float(np.mean([r["loss"] for r in rows])),
           "cohorts": {}}
    for c in COHORTS:
        out["cohorts"][c] = {m: float(np.nanmean([r["cohorts"][c][m] for r in rows]))
                             for m in ("auroc", "sensitivity", "specificity", "loss")}
        out["cohorts"][c]["n"], out["cohorts"][c]["n_MI"] = rows[0]["cohorts"][c]["n"], rows[0]["cohorts"][c]["n_MI"]
    return out


def run(a, log=print):
    backend = make_backend(a)
    cfg = backend_config(a, backend, a.rounds)
    clients = cohort_mi_skew(load_clients(a, backend), a.cohort_mi, seed=0)
    pw = C.set_class_weight(backend, clients)
    ds = C.data_share(clients, a.hospital)
    log(f"training records: {describe(clients)} | class weight {pw}")
    if a.hospital is not None:
        log(f"hospital {a.hospital} only: {describe({a.hospital: clients[a.hospital]})}")

    t0 = time.time()
    perf = {}
    table = C.coalition_table(cfg, clients, backend, a.seeds, log=log, perf=perf, hospital=a.hospital,
                              scope=a.scope)
    res = {"design": a.design, "hospital": a.hospital, "scope": a.scope if a.hospital else None,
           "hospital_training_records": describe({a.hospital: clients[a.hospital]}) if a.hospital else None, "cohort_mi": a.cohort_mi, "backend": a.backend, "synthetic": a.synthetic,
           "seeds": a.seeds, "rounds": a.rounds, "data_share": ds.tolist(), "class_weight": pw,
           "training_records": describe(clients), "utilities": {}}
    for u in ("loss", "loss_bal", "auroc"):
        s = C.shapley_summary(table, u)
        res["utilities"][u] = {"phi": s["phi"].tolist(), "share": s["share"].tolist(),
                               "share_ci": [x.tolist() for x in s["share_ci"]],
                               "phi_ci": [x.tolist() for x in s["phi_ci"]],
                               "pull": (s["share"] / ds).tolist(),
                               "pull_ci": [(x / ds).tolist() for x in s["share_ci"]],
                               "phi_per_seed": s["phi_per_seed"].tolist()}
    ref = np.array(res["utilities"]["loss"]["share"])
    res["leave_one_out"] = {}
    for u in ("loss", "auroc"):
        l = C.loo_summary(table, u)
        res["leave_one_out"][u] = {"phi": l["phi"].tolist(), "share": l["share"].tolist(),
                                   "share_per_seed": l["share_per_seed"].tolist(),
                                   "share_sd_over_seeds": l["share_per_seed"].std(0).tolist(),
                                   "sum_over_v_all": l["sum_over_v_all"],
                                   "vs_shapley": C.agreement(l["share"], res["utilities"][u]["share"])}
    res["performance"] = {("all" if len(S) == N_COHORTS else "without_" + COHORTS[[z for z in C.ALL if z not in S][0]]):
                          _perf_mean(rows) for S, rows in perf.items()}
    res["cross_matrix"] = C.cross_matrix(table).tolist()

    # ---- training order: same value function, every order
    mean_v = {S: float(table[S]["loss"].mean()) for S in table}
    om = np.array([C.share(C.order_marginals(mean_v, o)) for o in C.ORDERS])
    first = {COHORTS[c]: C.share(np.mean([C.order_marginals(mean_v, o) for o in C.ORDERS if o[0] == c], 0)).tolist()
             for c in range(N_COHORTS)}
    last = {COHORTS[c]: C.share(np.mean([C.order_marginals(mean_v, o) for o in C.ORDERS if o[-1] == c], 0)).tolist()
            for c in range(N_COHORTS)}
    seed_shares = np.array([C.share(p) for p in res["utilities"]["loss"]["phi_per_seed"]])
    res["order"] = {
        "single_order_share_min": om.min(0).tolist(), "single_order_share_max": om.max(0).tolist(),
        "single_order_share_sd": om.std(0).tolist(),
        "kendalls_w_orders": C.kendalls_w([C.ranks(r) for r in om]),
        "mean_share_when_first": first, "mean_share_when_last": last,
        "own_share_when_first": [first[c][z] for z, c in enumerate(COHORTS)],
        "own_share_when_last": [last[c][z] for z, c in enumerate(COHORTS)],
        "shapley_share_sd_over_seeds": seed_shares.std(0).tolist() if len(seed_shares) > 1 else None,
        "kendalls_w_shapley_seeds": C.kendalls_w([C.ranks(r) for r in seed_shares]),
        "order_average_equals_shapley": bool(np.allclose(
            np.mean([C.order_marginals(mean_v, o) for o in C.ORDERS], 0), C.shapley(mean_v)))}
    if a.sequential:
        rps = max(1, a.rounds // N_COHORTS)
        seq = np.array([[C.share(C.sequential_marginals(cfg, clients, backend, o, s, rps)) for o in C.ORDERS]
                        for s in a.seeds[:2]])                  # (seeds, orders, cohorts)
        flat = seq.reshape(-1, N_COHORTS)
        res["order"]["sequential"] = {
            "rounds_per_stage": rps, "share_min": flat.min(0).tolist(), "share_max": flat.max(0).tolist(),
            "share_sd": flat.std(0).tolist(), "kendalls_w": C.kendalls_w([C.ranks(r) for r in flat]),
            "order_averaged_share": seq.mean((0, 1)).tolist(),
            "order_averaged_vs_shapley": C.agreement(seq.mean((0, 1)), ref)}
        log("  sequential-training order experiment done")

    # ---- estimators vs the definition
    est = {"data_share": ds}
    it = {}
    if not a.no_step4:
        it = C.in_training_estimates(cfg, clients, backend, a.seeds)
        est.update({"grad_sum (Step 4 on main)": it["grad_sum"].mean(0), "grad_round_avg": it["grad_round_avg"].mean(0)})
    est.update({"single order (worst of 24)": om[np.argmax(np.abs(om - ref).mean(1))],
           "leave-one-out": np.array(res["leave_one_out"]["loss"]["share"])})
    res["estimators"] = {k: {"share": np.asarray(v).tolist(), **C.agreement(v, ref)} for k, v in est.items()}
    res["estimators_seed_sd"] = {k: it[k].std(0).tolist() for k in it}
    res["seconds"] = time.time() - t0

    rows = [{"coalition": "+".join(COHORTS[z] for z in S) or "(none)",
             **{f"v_{u}_mean": float(table[S][u].mean()) for u in C.UTILITIES},
             **{f"v_loss_seed{s}": float(table[S]["loss"][i]) for i, s in enumerate(a.seeds)}} for S in table]
    return res, pd.DataFrame(rows)


def report(r):
    U = r["utilities"]
    L = [f"# Cohort contribution — {r['design']}, cohort MI {r['cohort_mi']} "
         f"({r['backend']}{', synthetic data' if r['synthetic'] else ''})", "",
         f"Seeds {r['seeds']}, {r['rounds']} FedAvg rounds, DP noise off. Training records: {r['training_records']}.", "",
         "**Definition.** Contribution = Shapley value of the cohort, with value v(S) = drop in validation loss "
         "of the federated model trained on cohorts S only, averaged over seeds. Share = its fraction of the total. "
         "Pull = share / data share: above 1 means the cohort teaches the model more than its size suggests.", ""]
    if r.get("hospital") and r.get("scope") == "local":
        L += [f"**Hospital {r['hospital']} alone.** The model is trained at hospital {r['hospital']} only, on each "
              "coalition of its cohorts (no other hospitals). v(S) = drop in validation loss on the pooled validation "
              "set of all hospitals, against the untrained model. Data share = the hospital's own mix: "
              f"{r['hospital_training_records']}.", ""]
    elif r.get("hospital"):
        L += [f"**Hospital {r['hospital']} within the federation.** Only hospital {r['hospital']}'s training data is cut to each "
              "coalition; the other hospitals keep all theirs. v(S) = drop in validation loss against the federation "
              f"trained without hospital {r['hospital']}, so the values split what this hospital adds to the global "
              f"model among its cohorts. Data share = the hospital's own mix: {r['hospital_training_records']}.", ""]
    L += ["## Contribution (validation loss, pooled)", "",
         "| Cohort | Data share | Shapley value (loss units) | Shapley share | 95% CI | Pull | Pull 95% CI |",
         "|---|---|---|---|---|---|---|"]
    u = U["loss"]
    for z, c in enumerate(COHORTS):
        L.append(f"| {c} | {pct(r['data_share'][z])} | {u['phi'][z]:.4f} | **{pct(u['share'][z])}** | "
                 f"{ci_pct(u['share_ci'][0][z], u['share_ci'][1][z])} | {u['pull'][z]:.2f} | "
                 f"[{u['pull_ci'][0][z]:.2f}, {u['pull_ci'][1][z]:.2f}] |")
    L += ["", "When a Shapley value is negative (the cohort's data makes the pooled model worse), shares no longer "
          "read as parts of a whole; compare the Shapley values instead.", "", "The intervals cover training randomness only (seeds). Whether a pull is a real demographic effect is "
          "tested against the permutation null in `exp_validate_estimator.py`.", "",
          "## Other utilities", "", "| Cohort | Share, pooled loss | Share, cohort-balanced loss | Share, AUROC |",
          "|---|---|---|---|"]
    for z, c in enumerate(COHORTS):
        L.append(f"| {c} | {pct(U['loss']['share'][z])} | {pct(U['loss_bal']['share'][z])} | {pct(U['auroc']['share'][z])} |")
    lo = r["leave_one_out"]
    L += ["", "## Leave-one-out vs Shapley (same retrained models)", "",
          "Leave-one-out credits a cohort with v(all) − v(all without it): only what no other cohort can replace.", "",
          "| Cohort | Shapley share (loss) | LOO share (loss) | LOO SD over seeds | Shapley share (AUROC) | LOO share (AUROC) |",
          "|---|---|---|---|---|---|"]
    for z, c in enumerate(COHORTS):
        L.append(f"| {c} | {pct(U['loss']['share'][z])} | {pct(lo['loss']['share'][z])} | "
                 f"{100 * lo['loss']['share_sd_over_seeds'][z]:.1f} pts | {pct(U['auroc']['share'][z])} | {pct(lo['auroc']['share'][z])} |")
    L += ["", f"LOO values add up to {100 * lo['loss']['sum_over_v_all']:.0f}% of v(all) (Shapley always adds up to 100%). "
          f"LOO vs Shapley (loss): error {lo['loss']['vs_shapley']['mae_pts']:.1f} pts, "
          f"τ {lo['loss']['vs_shapley']['kendall_tau']:.2f}.", "",
          "## Test performance of the full model and of each model trained without one cohort", "",
          "| Model | Overall AUROC | " + " | ".join(f"{c} AUROC / sens / spec" for c in COHORTS) + " |",
          "|---|---|" + "---|" * N_COHORTS]
    for k, p in sorted(r["performance"].items(), key=lambda kv: kv[0] != "all"):
        L.append(f"| {k} | {p['auroc']:.3f} | " + " | ".join(
            f"{p['cohorts'][c]['auroc']:.3f} / {pct(p['cohorts'][c]['sensitivity'])} / {pct(p['cohorts'][c]['specificity'])}"
            for c in COHORTS) + " |")
    M = np.array(r["cross_matrix"])
    L += ["", "## Cross-contribution (Shapley value on each cohort's validation loss)", "",
          "Row = cohort whose training data is credited; column = cohort whose validation loss falls.", "",
          "| from \\ on | " + " | ".join(COHORTS) + " |", "|---|" + "---|" * N_COHORTS]
    for z, c in enumerate(COHORTS):
        L.append(f"| {c} | " + " | ".join(f"{M[z, d]:.4f}" for d in range(N_COHORTS)) + " |")
    o = r["order"]
    L += ["", "## Training order", "",
          f"Each cohort's share when cohorts are added one at a time, over all 24 orders (same models):", "",
          "| Cohort | Shapley share | Single-order min | max | SD over orders | Shapley SD over seeds |",
          "|---|---|---|---|---|---|"]
    for z, c in enumerate(COHORTS):
        sd_seed = o["shapley_share_sd_over_seeds"]
        L.append(f"| {c} | {pct(u['share'][z])} | {pct(o['single_order_share_min'][z])} | "
                 f"{pct(o['single_order_share_max'][z])} | {100 * o['single_order_share_sd'][z]:.1f} pts | "
                 f"{'—' if sd_seed is None else f'{100 * sd_seed[z]:.1f} pts'} |")
    if "own_share_when_first" in o:
        L += ["", "Credit by position (average over the 6 orders with the cohort in that position):", "",
              "| Cohort | Share when added first | Share when added last |", "|---|---|---|"]
        L += [f"| {c} | {pct(o['own_share_when_first'][z])} | {pct(o['own_share_when_last'][z])} |"
              for z, c in enumerate(COHORTS)]
    L += ["", f"Ranking agreement across the 24 orders (Kendall's W, 1 = identical): **{o['kendalls_w_orders']:.2f}**. "
          f"Across seeds for Shapley: **{o['kendalls_w_shapley_seeds']:.2f}**. "
          f"Average over orders equals Shapley: {o['order_average_equals_shapley']}.", ""]
    if "sequential" in o:
        s = o["sequential"]
        L += ["**Sequential training** (one cohort added per stage, "
              f"{s['rounds_per_stage']} rounds each, every order):", "",
              "| Cohort | min share | max share | SD | order-averaged |", "|---|---|---|---|---|"]
        for z, c in enumerate(COHORTS):
            L.append(f"| {c} | {pct(s['share_min'][z])} | {pct(s['share_max'][z])} | "
                     f"{100 * s['share_sd'][z]:.1f} pts | {pct(s['order_averaged_share'][z])} |")
        L += ["", f"Kendall's W across orders: {s['kendalls_w']:.2f}. Order-averaged vs Shapley: "
              f"error {s['order_averaged_vs_shapley']['mae_pts']:.1f} pts, τ {s['order_averaged_vs_shapley']['kendall_tau']:.2f}.", ""]
    L += ["## Estimators scored against the definition", "",
          "| Estimator | " + " | ".join(COHORTS) + " | Mean error | Kendall τ | Same ranking |",
          "|---|" + "---|" * (N_COHORTS + 3)]
    for k, e in r["estimators"].items():
        L.append(f"| {k} | " + " | ".join(pct(x) for x in e["share"]) +
                 f" | {e['mae_pts']:.1f} pts | {e['kendall_tau']:.2f} | {'yes' if e['same_ranking'] else 'no'} |")
    L += ["", f"Run time {r['seconds'] / 60:.1f} min."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", default="random_one_skewed", choices=DESIGNS)
    ap.add_argument("--cohort-mi", default="natural", choices=list(COHORT_MI_LEVELS))
    ap.add_argument("--backend", default="torch", choices=["torch", "numpy"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--no-step4", action="store_true", help="skip the in-training gradient estimates (saves 1 run per seed)")
    ap.add_argument("--hospital", type=int, default=None,
                    help="contribution of the cohorts inside one hospital: only its data is cut to each "
                         "coalition, the other hospitals keep all theirs (16 runs per seed, all near full size)")
    ap.add_argument("--scope", default="local", choices=["local", "federation"],
                    help="with --hospital: local = the hospital trains alone on each coalition of its cohorts "
                         "(fast, clear signal); federation = the other hospitals keep training with it "
                         "(one hospital's cohorts then move the global model very little)")
    ap.add_argument("--sequential", action="store_true", help="also run the sequential-training order experiment")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default=None)
    add_data_source(ap)
    a = ap.parse_args()

    res, coal = run(a)
    if a.hospital is not None and (a.sequential or not a.no_step4):
        raise SystemExit("--hospital goes with --no-step4 and without --sequential")
    out = os.path.join(a.results, "contribution", f"{a.design}__mi-{a.cohort_mi}"
                       + (f"__hospital{a.hospital}-{a.scope}" if a.hospital is not None else ""),
                       a.backend + ("-synthetic" if a.synthetic else ""))
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "contribution.json"), "w"), indent=1, default=float)
    open(os.path.join(out, "contribution.md"), "w").write(report(res))
    coal.to_csv(os.path.join(out, "coalitions.csv"), index=False)
    print(report(res))
    print(f"wrote {out}/contribution.json, contribution.md, coalitions.csv")


if __name__ == "__main__":
    main()
