"""
Pool every finished run (Steps 2-5 + Step 7) across designs and seeds.

    python summarize.py --backend torch

Inputs   results/<design>/<backend>_seed<s>/federated.json and validation.json
Outputs  results/summary_<backend>.md          readable tables
         results/summary_<backend>_cohorts.csv one row per (design, seed, cohort)

Answers the evaluation questions in Step 7:
  - how accurately the estimate matches reference Shapley values, by skew level
  - how that accuracy changes with the privacy level (noise multiplier / epsilon)
  - whether contribution relates to per-cohort sensitivity and specificity
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl.cli import DESIGNS
from cohort_fl.cohorts import COHORTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--backend", default="torch", choices=["torch", "numpy"])
    a = ap.parse_args()

    runs, cohorts, sweep = [], [], []
    for vpath in sorted(glob.glob(os.path.join(a.results, "*", f"{a.backend}_seed*", "validation.json"))):
        d = os.path.dirname(vpath)
        fed = json.load(open(os.path.join(d, "federated.json")))
        val = json.load(open(vpath))
        c = fed["config"]
        main_key = f"{float(fed['main_noise']):g}"
        L = fed["levels"][main_key]
        for k, lv in val["levels"].items():
            sweep.append({"design": c["design"], "seed": c["seed"], "noise": lv["noise"], "epsilon": lv["epsilon"],
                          "same": lv["estimate_vs_shapley"]["same_order"], "tau": lv["estimate_vs_shapley"]["kendall_tau"],
                          "err": lv["estimate_vs_shapley"]["mean_abs_error"]})
        lv = val["levels"][main_key]
        runs.append({"design": c["design"], "seed": c["seed"], "tvd": L["step2"]["tvd_joint"],
                     "epsilon": L["epsilon"], "auroc": fed["oracle_test"]["auroc"], "released": len(fed["released"]),
                     **{f"est_{k}": v for k, v in lv["estimate_vs_shapley"].items()},
                     **{f"data_{k}": v for k, v in lv["data_share_vs_shapley"].items()}})
        for cn in fed["released"]:
            z = COHORTS.index(cn)
            o = fed["oracle_test"]["cohorts"][cn]
            ds = L["step2"]["data_share"][z]
            cohorts.append({"design": c["design"], "seed": c["seed"], "cohort": cn, "data_share": ds,
                            "mi_rate": L["step2"]["mi_rate"][z],
                            "contribution_share": L["step4"]["contribution_share"][z],
                            "shapley_share": val["shapley_share"][cn],
                            "pull": L["step4"]["pull"][z], "reference_pull": val["shapley_share"][cn] / ds,
                            "sensitivity": o["sensitivity"], "specificity": o["specificity"], "auroc": o["auroc"]})
    if not runs:
        sys.exit(f"no finished runs for backend {a.backend} under {a.results}/ (need federated.json and validation.json)")
    R, C, S = pd.DataFrame(runs), pd.DataFrame(cohorts), pd.DataFrame(sweep)
    C.to_csv(os.path.join(a.results, f"summary_{a.backend}_cohorts.csv"), index=False)

    md = [f"# Pooled results — {a.backend} model", "",
          f"{len(R)} runs: {R.design.nunique()} designs × {R.seed.nunique()} seed(s). "
          f"Operational privacy level ε ≈ {R.epsilon.mean():.1f} (δ = 1e-5, record-level). "
          f"Global model test AUROC {R.auroc.mean():.3f} on average.", "",
          "## Estimate vs reference Shapley values, by skew level", "",
          "| Design | Mean TVD | Same ranking | Kendall τ | Share error | Data share alone: same ranking | τ | Share error |",
          "|---|---|---|---|---|---|---|---|"]
    for dname in DESIGNS + ["all"]:
        g = R if dname == "all" else R[R.design == dname]
        if not len(g):
            continue
        b = "**" if dname == "all" else ""
        md.append(f"| {b}{dname}{b} | {'' if dname == 'all' else f'{g.tvd.mean():.3f}'} | {g.est_same_order.sum()}/{len(g)} | "
                  f"{g.est_kendall_tau.mean():.2f} | {100 * g.est_mean_abs_error.mean():.1f} pts | "
                  f"{g.data_same_order.sum()}/{len(g)} | {g.data_kendall_tau.mean():.2f} | "
                  f"{100 * g.data_mean_abs_error.mean():.1f} pts |")
    md += ["", "Share error = mean absolute difference between estimated and reference contribution shares, "
           "in percentage points.", "", "## Estimate accuracy by privacy level (all designs and seeds)", "",
           "| Noise multiplier | ε | Same ranking | Kendall τ | Share error |", "|---|---|---|---|---|"]
    for z, g in S.groupby("noise"):
        md.append(f"| {z:g} | {g.epsilon.mean():.1f} | {g.same.sum()}/{len(g)} | {g.tau.mean():.2f} | "
                  f"{100 * g.err.mean():.1f} pts |")
    # relationship with sensitivity / specificity: centre within each run so run-level shifts drop out
    cen = C.copy()
    for col in ["pull", "reference_pull", "data_share", "mi_rate", "sensitivity", "specificity"]:
        cen[col] = C[col] - C.groupby(["design", "seed"])[col].transform("mean")
    md += ["", "## Relationship with per-cohort sensitivity and specificity", "",
           f"Spearman correlation over {len(C)} cohort-runs, each value centred within its run.", "",
           "| Predictor | vs sensitivity | vs specificity |", "|---|---|---|"]
    for col, name in [("pull", "Estimated pull (contribution share ÷ data share)"),
                      ("reference_pull", "Reference pull (Shapley share ÷ data share)"),
                      ("data_share", "Data share"), ("mi_rate", "MI rate")]:
        md.append(f"| {name} | {spearmanr(cen[col], cen.sensitivity)[0]:+.2f} | "
                  f"{spearmanr(cen[col], cen.specificity)[0]:+.2f} |")
    M = C.groupby(["design", "cohort"], sort=False).mean(numeric_only=True).reset_index()
    md += ["", "## Cohorts (mean over seeds)", "",
           "| Design | Cohort | Data share | MI rate | Contribution share | Reference Shapley share | Pull | "
           "Reference pull | Sensitivity | Specificity | AUROC |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for dname in DESIGNS:
        for cn in COHORTS:
            r = M[(M.design == dname) & (M.cohort == cn)]
            if len(r):
                r = r.iloc[0]
                md.append(f"| {dname} | {cn} | {100 * r.data_share:.1f}% | {100 * r.mi_rate:.1f}% | "
                          f"{100 * r.contribution_share:.1f}% | {100 * r.shapley_share:.1f}% | {r.pull:.2f} | "
                          f"{r.reference_pull:.2f} | {100 * r.sensitivity:.1f}% | {100 * r.specificity:.1f}% | "
                          f"{r.auroc:.3f} |")
    out = os.path.join(a.results, f"summary_{a.backend}.md")
    with open(out, "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {out} and summary_{a.backend}_cohorts.csv")


if __name__ == "__main__":
    main()
