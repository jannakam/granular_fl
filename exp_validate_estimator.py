"""
VALIDATE THE CONTRIBUTION ESTIMATE against answers known in advance.

    python exp_validate_estimator.py --backend numpy --synthetic --design realistic
    python exp_validate_estimator.py --design controlled_even --seeds 0 1 2 --permutations 10   # CNN: slow

Checks (DP noise off):

  P1  label-noise dose response: scramble 0%, 30%, 60% of one cohort's training
      diagnoses (shuffled among those records, so its MI rate is unchanged).
      That cohort's contribution must fall as the noise rises.
  P2  remove one cohort's MI cases (keep its normals). Its Shapley share must
      fall to under half of what it was.
  P3  permutation null: shuffle cohort labels across all training records, so
      the 'cohorts' are random groups of the same sizes. Every pull must be
      near 1. It is not exactly 1: with diminishing returns, small random
      groups get more than their size share. That is why a cohort is judged
      against the null, not against 1, and why P3 is reported, not passed or
      failed. Use 50+ shuffles for publication (p-values are at least 1/(n+1)).
      Repeating the shuffle gives a null distribution; a real cohort's pull is a
      detectable demographic effect if it lies outside that distribution
      (p-value per cohort).
  P4  the in-training estimates (gradient alignment) are scored in P1-P3 too:
      do they move the right way?

Outputs  results/validation/<design>__mi-<level>/<backend>[-synthetic]/validation_suite.json, .md
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl.cli import DESIGNS, add_data_source, backend_config, load_clients, make_backend
from cohort_fl.cohorts import COHORTS, N_COHORTS
from cohort_fl import contribution as C
from cohort_fl.scenarios import COHORT_MI_LEVELS, cohort_mi_skew, drop_mi, scramble_labels, shuffle_cohorts


GRAD = True                    # --no-grad turns the in-training (gradient) estimates off


def shares(cfg, clients, backend, seeds, log, keep=None):
    C.set_class_weight(backend, clients)
    t = C.coalition_table(cfg, clients, backend, seeds, log=lambda *_: None)
    s = C.shapley_summary(t, "loss", n_boot=2000 if len(seeds) > 1 else 0)
    if keep is not None:          # seed-level coalition values, for the record
        keep.append({"+".join(COHORTS[z] for z in S) or "(none)": t[S]["loss"].tolist() for S in t})
    out = {"phi": s["phi"], "share": s["share"], "data_share": C.data_share(clients),
           "share_lo": s["share_ci"][0], "share_hi": s["share_ci"][1]}
    if GRAD:
        it = C.in_training_estimates(cfg, clients, backend, seeds)
        out.update({"grad_sum": it["grad_sum"].mean(0), "grad_round_avg": it["grad_round_avg"].mean(0)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", default="random_one_skewed", choices=DESIGNS)
    ap.add_argument("--cohort-mi", default="natural", choices=list(COHORT_MI_LEVELS))
    ap.add_argument("--backend", default="torch", choices=["torch", "numpy"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--target", default="OF", choices=COHORTS, help="cohort whose data is altered in P1 and P2")
    ap.add_argument("--noise-levels", default="0,0.3,0.6")
    ap.add_argument("--permutations", type=int, default=20)
    ap.add_argument("--perm-seeds", nargs="+", type=int, default=None,
                    help="seeds per shuffle in P3 (default: the first of --seeds; the null is then wider "
                         "than the observed seed average, so the test is conservative)")
    ap.add_argument("--no-grad", action="store_true", help="skip the in-training gradient estimates (P4)")
    ap.add_argument("--skip", nargs="*", default=[], choices=["P1", "P2", "P3"])
    ap.add_argument("--tag", default="", help="suffix for the output folder")
    ap.add_argument("--baseline-from", default=None,
                    help="validation_suite.json of an earlier run with the same design and seeds: reuse its baseline")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default=None)
    add_data_source(ap)
    a = ap.parse_args()
    global GRAD
    GRAD = not a.no_grad
    est_keys = ("share", "grad_sum", "grad_round_avg") if GRAD else ("share",)
    perm_seeds = a.perm_seeds or a.seeds[:1]
    tables = []

    backend = make_backend(a)
    cfg = backend_config(a, backend, a.rounds)
    base_clients = cohort_mi_skew(load_clients(a, backend), a.cohort_mi, seed=0)
    tgt = COHORTS.index(a.target)
    t0 = time.time()
    log = print
    if a.baseline_from:
        C.set_class_weight(backend, base_clients)
        base = {k: np.asarray(v) for k, v in json.load(open(a.baseline_from))["baseline"].items()}
    else:
        base = shares(cfg, base_clients, backend, a.seeds, log, keep=tables)
    log(f"baseline Shapley share {dict(zip(COHORTS, np.round(100 * base['share'], 1)))}")

    # P1 label noise
    p1 = []
    for f in ([] if "P1" in a.skip else [float(x) for x in a.noise_levels.split(",")]):
        r = base if f == 0 else shares(cfg, scramble_labels(base_clients, tgt, f), backend, a.seeds, log, keep=tables)
        p1.append({"flip": f, **{k: np.asarray(v).tolist() for k, v in r.items()}})
        log(f"P1 scramble {f:.0%}: {a.target} phi {r['phi'][tgt]:.4f}, share {100 * r['share'][tgt]:.1f}%")
    seq = lambda key: [x[key][tgt] for x in p1]
    p1_pass = {k: bool(np.all(np.diff(seq(k)) < 0)) for k in ("phi",) + est_keys} if p1 else {}

    # P2 drop MI
    p2 = {}
    if "P2" not in a.skip:
        r2 = shares(cfg, drop_mi(base_clients, tgt), backend, a.seeds, log, keep=tables)
        p2 = {k: {"before": float(base[k][tgt]), "after": float(r2[k][tgt]),
                  "pass": bool(r2[k][tgt] < 0.5 * base[k][tgt])} for k in est_keys}
        p2["share_ci_after"] = [float(r2["share_lo"][tgt]), float(r2["share_hi"][tgt])]
        log(f"P2 {a.target} MI removed: share {100 * base['share'][tgt]:.1f}% -> {100 * r2['share'][tgt]:.1f}%")

    # P3 permutation null
    null = []
    for i in range(0 if "P3" in a.skip else a.permutations):
        r = shares(cfg, shuffle_cohorts(base_clients, seed=i), backend, perm_seeds, log)
        null.append({k: (np.asarray(r[k]) / r["data_share"]) for k in est_keys})
        log(f"P3 permutation {i + 1}/{a.permutations}: pull {np.round(null[-1]['share'], 2)}")
    p3 = {}
    for k in (est_keys if null else ()):
        N = np.array([n[k] for n in null])                       # (perm, cohort)
        obs = np.asarray(base[k]) / base["data_share"]
        dev_null = np.abs(N - 1).max(1)                          # max deviation across cohorts, per permutation
        mu = N.mean(0)                                           # null centre per cohort (absorbs group-size effects)
        pvals = [(1 + np.sum(np.abs(N[:, z] - mu[z]) >= abs(obs[z] - mu[z]))) / (1 + len(N)) for z in range(N_COHORTS)]
        p3[k] = {"observed_pull": obs.tolist(), "null_pull_mean": N.mean(0).tolist(),
                 "null_pull_lo": np.percentile(N, 2.5, 0).tolist(), "null_pull_hi": np.percentile(N, 97.5, 0).tolist(),
                 "null_max_dev_95": float(np.percentile(dev_null, 95)), "p_value": pvals,
                 "null_max_abs_mean_dev": float(np.max(np.abs(N.mean(0) - 1)))}

    res = {"design": a.design, "cohort_mi": a.cohort_mi, "backend": a.backend, "synthetic": a.synthetic,
           "seeds": a.seeds, "target": a.target, "baseline": {k: np.asarray(v).tolist() for k, v in base.items()},
           "P1_label_noise": {"steps": p1, "monotone_decrease": p1_pass}, "P2_drop_mi": p2, "P3_permutation_null": p3,
           "perm_seeds": perm_seeds, "permutations": len(null), "gradient_estimates": GRAD,
           "coalition_tables_loss": tables, "seconds": time.time() - t0}
    out = os.path.join(a.results, "validation", f"{a.design}__mi-{a.cohort_mi}",
                       a.backend + ("-synthetic" if a.synthetic else "") + a.tag)
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "validation_suite.json"), "w"), indent=1, default=float)
    md = report(res)
    open(os.path.join(out, "validation_suite.md"), "w").write(md)
    print(md)
    print(f"wrote {out}/validation_suite.json, validation_suite.md")


def report(r):
    ok = lambda b: "pass" if b else "**fail**"
    t, tz = r["target"], COHORTS.index(r["target"])
    est = [("Shapley (definition)", "share")]
    if r.get("gradient_estimates", True):
        est += [("grad_sum (Step 4 on main)", "grad_sum"), ("grad_round_avg", "grad_round_avg")]
    pct = lambda x: f"{100 * x:.1f}%"
    L = [f"# Estimator validation — {r['design']}, cohort MI {r['cohort_mi']} "
         f"({r['backend']}{', synthetic data' if r['synthetic'] else ''})", "",
         f"Seeds {r['seeds']}, DP noise off. Altered cohort in P1/P2: {t}. "
         f"P3: {r.get('permutations', 0)} shuffles, seeds {r.get('perm_seeds')}.", "",
         "## Pass / fail", "", "| Check | " + " | ".join(e[0] for e in est) + " |", "|---" * (len(est) + 1) + "|"]
    if r["P1_label_noise"]["steps"]:
        L.append(f"| P1 {t} share falls as its labels get noisier | " +
                 " | ".join(ok(r["P1_label_noise"]["monotone_decrease"][k]) for _, k in est) + " |")
    if r["P2_drop_mi"]:
        L.append(f"| P2 {t} share halves when its MI cases are removed | " +
                 " | ".join(ok(r["P2_drop_mi"][k]["pass"]) for _, k in est) + " |")
    if r["P3_permutation_null"]:
        L.append("| P3 (reported) largest distance of a null mean pull from 1 | " +
                 " | ".join(f"{r['P3_permutation_null'][k]['null_max_abs_mean_dev']:.2f}" for _, k in est) + " |")
    if r["P1_label_noise"]["steps"]:
        L += ["", "## P1 label noise", "",
              f"| Scrambled | {t} Shapley value | {t} share (95% CI) | all shares YM/OM/YF/OF |" +
              "".join(f" {n} share |" for n, k in est[1:]), "|---|---|---|---|" + "---|" * (len(est) - 1)]
        for s in r["P1_label_noise"]["steps"]:
            ci = f" ({100 * s['share_lo'][tz]:.1f}, {100 * s['share_hi'][tz]:.1f})" if "share_lo" in s else ""
            L.append(f"| {100 * s['flip']:.0f}% | {s['phi'][tz]:.4f} | {pct(s['share'][tz])}{ci} | "
                     + " / ".join(f"{100 * x:.1f}" for x in s["share"]) + " |"
                     + "".join(f" {pct(s[k][tz])} |" for _, k in est[1:]))
    if r["P2_drop_mi"]:
        L += ["", "## P2 MI cases removed", "", "| Estimator | before | after |", "|---|---|---|"]
        for name, k in est:
            L.append(f"| {name} | {pct(r['P2_drop_mi'][k]['before'])} | {pct(r['P2_drop_mi'][k]['after'])} |")
    if r["P3_permutation_null"]:
        p = r["P3_permutation_null"]["share"]
        L += ["", "## P3 Is each cohort's pull a real demographic effect?", "",
              "Observed pull (Shapley) against the permutation null, where cohort labels are shuffled.", "",
              "| Cohort | Observed pull | Null mean pull | Null 95% range | p-value |", "|---|---|---|---|---|"]
        for z, c in enumerate(COHORTS):
            L.append(f"| {c} | {p['observed_pull'][z]:.2f} | {p['null_pull_mean'][z]:.2f} | "
                     f"[{p['null_pull_lo'][z]:.2f}, {p['null_pull_hi'][z]:.2f}] | {p['p_value'][z]:.3f} |")
        L += ["", "p-value = share of shuffles whose pull is at least as far from the null centre as the observed one. "
              "With n shuffles the smallest possible p-value is 1/(n+1)."]
    L += ["", f"Run time {r['seconds'] / 60:.1f} min."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
