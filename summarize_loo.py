"""
Leave-one-out vs Shapley from finished contribution runs, without retraining.

    python summarize_loo.py results/contribution/*/torch

Reads coalitions.csv (seed-averaged v(S) for every coalition) written by
exp_contribution.py and recomputes both values from it. Runs made before
leave-one-out was added to exp_contribution.py work too.
"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl import contribution as C
from cohort_fl.cohorts import COHORTS


def table_from_csv(path, utility):
    df = pd.read_csv(path)
    v = {}
    for _, r in df.iterrows():
        S = () if r["coalition"] == "(none)" else tuple(sorted(COHORTS.index(c) for c in r["coalition"].split("+")))
        v[S] = float(r[f"v_{utility}_mean"])
    return v


def main():
    dirs = sys.argv[1:]
    if not dirs:
        sys.exit(__doc__)
    L = ["# Leave-one-out vs Shapley", "",
         "| Run | Utility | " + " | ".join(f"{c} Shapley / LOO" for c in COHORTS) + " | LOO sum ÷ v(all) | τ |",
         "|---|---|" + "---|" * (len(COHORTS) + 2)]
    for d in dirs:
        f = os.path.join(d, "coalitions.csv")
        if not os.path.exists(f):
            continue
        for u in ("loss", "auroc"):
            v = table_from_csv(f, u)
            sh, lo = C.share(C.shapley(v)), C.leave_one_out(v)
            ag = C.agreement(C.share(lo), sh)
            L.append(f"| {os.path.relpath(d, 'results')} | {u} | " +
                     " | ".join(f"{100 * sh[z]:.1f}% / {100 * C.share(lo)[z]:.1f}%" for z in range(len(COHORTS))) +
                     f" | {100 * lo.sum() / v[C.ALL]:.0f}% | {ag['kendall_tau']:.2f} |")
    print("\n".join(L))


if __name__ == "__main__":
    main()
