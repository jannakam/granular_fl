"""
CHEAPER WAYS TO GET THE GROUP SHAPLEY VALUE, scored against the exact one.

    python exp_approximations.py --backend torch --design random_one_skewed --seeds 0 1 2 3 4 \
        --table results/contribution/random_one_skewed__mi-natural/torch/coalitions.csv
    python exp_approximations.py --backend numpy --synthetic --design random_one_skewed --seeds 0 1

The exact group Shapley value retrains one model per combination of groups
(2^n - 1 extra runs per seed). This compares it with estimates that need fewer
runs, on the same data, design and seeds:

  leave-one-out          n + 1 models (reported for reference; a different quantity)
  permutation sampling   k random orders of the groups; trains only the coalitions
                         those orders visit (Monte Carlo Shapley, Castro et al. 2009;
                         TMC truncation as in Ghorbani & Zou 2019). Scored on the
                         exact coalition table, so its error is sampling error only.
  group reconstruction   ONE training run: each hospital also sends a securely
                         aggregated update per group every round, and the server
                         rebuilds what each coalition would have learned
                         (one-round OR and multi-round MR, Song et al. 2019),
                         see cohort_fl.contribution.group_reconstruction.

--table: the coalitions.csv written by exp_contribution.py for the same design,
backend and seeds (exact values). Without it the exact table is computed here.

Outputs  results/approximations/<design>/<backend>[-synthetic]/approximations.json, .md
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl.cli import DESIGNS, add_data_source, backend_config, load_clients, make_backend
from cohort_fl.cohorts import COHORTS, N_COHORTS
from cohort_fl import contribution as C
from cohort_fl.scenarios import cohort_mi_skew


def table_from_csv(path, seeds):
    df = pd.read_csv(path)
    out = {}
    for _, r in df.iterrows():
        S = () if r["coalition"] == "(none)" else tuple(sorted(COHORTS.index(x) for x in r["coalition"].split("+")))
        out[S] = np.array([float(r[f"v_loss_seed{s}"]) for s in seeds])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", default="random_one_skewed", choices=DESIGNS)
    ap.add_argument("--cohort-mi", default="natural")
    ap.add_argument("--backend", default="torch", choices=["torch", "numpy"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--table", default=None)
    ap.add_argument("--repeats", type=int, default=1000, help="random repeats of permutation sampling")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default=None)
    add_data_source(ap)
    a = ap.parse_args()

    backend = make_backend(a)
    cfg = backend_config(a, backend, a.rounds)
    clients = cohort_mi_skew(load_clients(a, backend), a.cohort_mi, seed=0)
    C.set_class_weight(backend, clients)

    t0 = time.time()
    if a.table:
        tab = table_from_csv(a.table, a.seeds)
        exact_secs = None
    else:
        t = C.coalition_table(cfg, clients, backend, a.seeds)
        tab = {S: t[S]["loss"] for S in t}
        exact_secs = (time.time() - t0) / len(a.seeds)
    mean_v = {S: float(tab[S].mean()) for S in tab}
    exact = C.shapley(mean_v)
    ref = C.share(exact)

    # one ordinary training run, for the cost unit
    t1 = time.time()
    C.train_fedavg(cfg, {k: clients[k]["train"] for k in clients}, backend, a.seeds[0])
    run_secs = time.time() - t1

    res = {"design": a.design, "backend": a.backend, "synthetic": a.synthetic, "seeds": a.seeds,
           "exact_share": ref.tolist(), "exact_phi": exact.tolist(), "seconds_one_run": run_secs,
           "exact_extra_runs_per_seed": len(C.COALITIONS) - 2, "estimators": {}}

    def score(name, phi, runs, extra=None):
        sh = C.share(phi)
        res["estimators"][name] = {"share": sh.tolist(), "runs_per_seed": runs, **C.agreement(sh, ref), **(extra or {})}

    loo = C.leave_one_out(mean_v)
    score("leave-one-out", loo, N_COHORTS)

    rng = np.random.default_rng(0)
    for trunc in (0.0, 0.05):
        for k in (1, 2, 3, 6, 12):
            maes, same, used = [], [], []
            for _ in range(a.repeats):
                phi, u = C.permutation_sampling(mean_v, k, rng, truncate=trunc)
                ag = C.agreement(C.share(phi), ref)
                maes.append(ag["mae_pts"]); same.append(ag["same_ranking"]); used.append(u)
            name = f"{'TMC' if trunc else 'MC'} sampling, {k} order{'s' if k > 1 else ''}"
            res["estimators"][name] = {"runs_per_seed": float(np.mean(used)), "mae_pts": float(np.mean(maes)),
                                       "mae_pts_p90": float(np.percentile(maes, 90)),
                                       "same_ranking_rate": float(np.mean(same)), "repeats": a.repeats}

    rec = []
    t2 = time.time()
    for s in a.seeds:
        rec.append(C.group_reconstruction(cfg, clients, backend, s))
    rec_secs = (time.time() - t2) / len(a.seeds)
    cost = rec_secs / run_secs - 1                        # extra runs beyond the ordinary one
    for key, name in (("or", "group reconstruction, one-round (OR)"), ("mr", "group reconstruction, multi-round (MR)")):
        per_seed = np.array([C.share(r[key]) for r in rec])
        score(name, np.mean([r[key] for r in rec], 0), round(cost, 2),
              {"share_sd_over_seeds": per_seed.std(0).tolist(), "seconds_per_seed": rec_secs,
               "per_seed_same_ranking_rate": float(np.mean([C.agreement(p, ref)["same_ranking"] for p in per_seed]))})
    res["seconds"] = time.time() - t0

    out = os.path.join(a.results, "approximations", a.design, a.backend + ("-synthetic" if a.synthetic else ""))
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "approximations.json"), "w"), indent=1, default=float)
    md = report(res)
    open(os.path.join(out, "approximations.md"), "w").write(md)
    print(md)
    print(f"wrote {out}/approximations.json, approximations.md")


def report(r):
    L = [f"# Approximating the group Shapley value — {r['design']} ({r['backend']}"
         f"{', synthetic' if r['synthetic'] else ''}), seeds {r['seeds']}", "",
         "Exact share (%): " + ", ".join(f"{c} {100 * x:.1f}" for c, x in zip(COHORTS, r["exact_share"])),
         f"Exact needs {r['exact_extra_runs_per_seed']} extra training runs per seed; one run takes "
         f"{r['seconds_one_run']:.0f} s here.", "",
         "| Estimate | Extra runs per seed | Mean abs. error (pts) | Same ranking | Shares YM/OM/YF/OF (%) |",
         "|---|---|---|---|---|"]
    for name, e in r["estimators"].items():
        sh = " / ".join(f"{100 * x:.1f}" for x in e["share"]) if "share" in e else "(varies)"
        same = f"{100 * e['same_ranking_rate']:.0f}% of repeats" if "same_ranking_rate" in e else \
            ("yes" if e["same_ranking"] else "no") + (f" (per seed {100 * e['per_seed_same_ranking_rate']:.0f}%)"
                                                     if "per_seed_same_ranking_rate" in e else "")
        L.append(f"| {name} | {e['runs_per_seed']:.2f} | {e['mae_pts']:.1f} | {same} | {sh} |")
    L += ["", "Permutation sampling is scored on the exact coalition table, so its error is pure sampling error; "
          "runs = distinct coalitions it visits. Reconstruction cost = its wall time per seed divided by one "
          "ordinary run, minus the ordinary run itself.", f"Run time {r['seconds'] / 60:.1f} min."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
