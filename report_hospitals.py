"""
Per-hospital counts for one partition design, and which evenly mixed hospital
is closest to the pooled mix (the example hospital for the slides).

    python report_hospitals.py --data data_full                 # random_one_skewed

Writes <results>/hospitals/<design>/hospitals.md and hospitals.json:
  - ECGs and MI per hospital x cohort (all splits, and training only)
  - each hospital's distance (TVD, cohort x diagnosis, training records) from
    the pooled mix; the most even hospital other than the skewed one is
    suggested as the example
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl.cli import DESIGNS
from cohort_fl.cohorts import COHORTS


def table(d):
    rows = []
    for k, g in d.groupby("client_id"):
        r = {"hospital": int(k), "ECGs": len(g), "MI": int(g.label.sum())}
        for z, c in enumerate(COHORTS):
            gz = g[g.cohort == z]
            r[f"{c} ECGs"], r[f"{c} MI"] = len(gz), int(gz.label.sum())
        rows.append(r)
    t = pd.DataFrame(rows)
    tot = t.drop(columns="hospital").sum()
    return pd.concat([t, pd.DataFrame([{"hospital": "all", **tot.to_dict()}])], ignore_index=True)


def md(t):
    cols = list(t.columns)
    return ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + \
           ["| " + " | ".join(f"{v:,}" if isinstance(v, (int, np.integer)) else str(v) for v in r) + " |"
            for r in t.itertuples(index=False)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", default="random_one_skewed", choices=DESIGNS)
    ap.add_argument("--data", default="data_full")
    ap.add_argument("--results", default="results")
    ap.add_argument("--skewed", type=int, default=1, help="the severely skewed hospital")
    a = ap.parse_args()
    rec = pd.read_csv(os.path.join(a.data, "records.csv"))
    asg = pd.read_csv(os.path.join(a.data, "partitions", a.design, "assignment.csv"))
    d = rec.merge(asg[["ecg_id", "client_id"]], on="ecg_id")
    tr = d[d.split == "train"]
    cell = lambda g: np.array([np.sum((g.cohort == z) & (g.label == y)) for z in range(4) for y in (0, 1)], float)
    pooled = cell(tr) / len(tr)
    tvd = {int(k): float(0.5 * np.abs(cell(g) / len(g) - pooled).sum()) for k, g in tr.groupby("client_id")}
    even = min((k for k in tvd if k != a.skewed), key=tvd.get)

    t_all, t_tr = table(d), table(tr)
    out = os.path.join(a.results, "hospitals", a.design)
    os.makedirs(out, exist_ok=True)
    L = [f"# Hospitals — {a.design}", "",
         f"{len(d):,} ECGs ({int(d.label.sum()):,} MI), one per patient, {d.client_id.nunique()} hospitals.", "",
         "## All splits (train + validation + test)", ""] + md(t_all) + \
        ["", "## Training records only", ""] + md(t_tr) + \
        ["", "## Distance from the pooled mix (TVD over cohort x diagnosis, training records; 0 = same mix)", "",
         "| Hospital | TVD |", "|---|---|"] + [f"| {k}{' (skewed)' if k == a.skewed else ''} | {v:.3f} |"
                                              for k, v in sorted(tvd.items())] + \
        ["", f"Skewed hospital: **{a.skewed}**. Most evenly mixed hospital (example for the slides): **{even}**."]
    open(os.path.join(out, "hospitals.md"), "w").write("\n".join(L) + "\n")
    json.dump({"design": a.design, "skewed": a.skewed, "even_example": even, "tvd": tvd,
               "all_splits": t_all.to_dict("records"), "train": t_tr.to_dict("records")},
              open(os.path.join(out, "hospitals.json"), "w"), indent=1, default=str)
    print("\n".join(L))
    print(f"\nwrote {out}/hospitals.md, hospitals.json")
    return even


if __name__ == "__main__":
    main()
