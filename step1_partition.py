"""
STEP 1b — Divide the patients among six simulated institutions.

    python step1_partition.py

Five partition designs, all over the same records:

  realistic            cardiac referral centre, women's hospital, general
                       hospitals A and B, private clinics A and B; the cardiac
                       centre also receives proportionally more MI patients
  controlled_even      \
  controlled_mild       |  random splits of each cohort x diagnosis cell over
  controlled_moderate   |  institutions, chosen to hit a target skew (mean TVD
  controlled_severe    /   ~0.05 / 0.20 / 0.35 / 0.50)
  demo_balanced           demographic skew: the same age/sex mix everywhere,
  demo_moderate           somewhat different mixes, or specialised
  demo_severe             institutions (women only, men only, older only ...)
  random_one_skewed       THE design from here on. Every patient goes to one of
                          the six institutions at random, except that
                          institution 1 is severely skewed: it only takes one
                          group (default women only, --skewed-group) and is
                          about as large as the others. Institutions 2-6 are
                          random mixes of everyone.

By default only random_one_skewed is written; --all-designs also rewrites the
earlier designs above (kept so older results can be reproduced).
Use it on the entire dataset:
    python step1_download.py --mirror aws --per-cell 0 --out data_full
    python step1_partition.py --data data_full

Every design keeps each cohort at >= --min-institutions institutions with
>= --min-train training records, so no cohort is suppressed by the
minimum-presence rule (Step 5) unless you tighten it on purpose.

Patients never cross institutions. Train / validation / test follow PTB-XL's
own patient-level folds (1-8 / 9 / 10).

Input   data/records.csv  (from step1_download.py)
Outputs data/partitions/<design>/assignment.csv   ecg_id, patient_id, client_id
        data/partitions/<design>/summary.csv      one row per institution
        data/partitions/overview.md               all designs, readable
        data/partitions/partition_config.json
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl.cohorts import COHORTS, COHORT_NAMES, N_COHORTS
from cohort_fl.skew import mean_tvds

N_CLIENTS = 6
CELLS = [(z, y) for z in range(N_COHORTS) for y in (0, 1)]          # 8 cohort x diagnosis cells

# Realistic design: relative weight of each cohort at each institution, and how
# strongly the institution over-receives MI patients (referral bias).
#                                   YM   OM   YF   OF    MI factor
REALISTIC = {
    1: ("Cardiac referral centre",    [1.0, 6.0, 0.3, 1.5], 3.0),
    2: ("Women's hospital",           [0.1, 0.1, 5.0, 3.0], 0.6),
    3: ("General hospital A",         [1.5, 1.5, 1.5, 1.5], 1.0),
    4: ("General hospital B",         [1.2, 2.0, 1.2, 2.0], 1.0),
    5: ("Private clinic A",           [3.0, 1.0, 2.0, 0.5], 0.5),
    6: ("Private clinic B",           [1.5, 1.0, 3.0, 1.0], 0.5),
}
# Demographic designs: how the four cohorts are spread over institutions, with MI
# cases following their cohort (no extra referral bias). Each institution's cohort
# weights are (1 - lam) * uniform + lam * SPECIALISED[k]:
#   demo_balanced  lam = 0     every institution has the same mix
#   demo_moderate  lam = 0.35  every institution has all four groups, in somewhat different amounts
#   demo_severe    lam = 1     specialised institutions: women only, men only, older only, ...
#                                   YM   OM   YF   OF
SPECIALISED = {
    1: ("Women's hospital",        [0.0, 0.0, 1.0, 1.0]),
    2: ("Men's / veterans' hospital", [1.0, 1.0, 0.0, 0.0]),
    3: ("Geriatric centre",        [0.0, 1.0, 0.0, 1.0]),
    4: ("Young adults' clinic",    [1.0, 0.0, 1.0, 0.0]),
    5: ("Cardiac centre",          [0.5, 1.0, 0.0, 0.5]),
    6: ("Community clinic",        [0.5, 0.0, 1.0, 0.0]),
}
DEMOGRAPHIC = {"demo_balanced": 0.0, "demo_moderate": 0.35, "demo_severe": 1.0}
# Random designs: which patients the one skewed institution may take.
#                                   cohort indices (YM 0, OM 1, YF 2, OF 3)
SKEWED_GROUPS = {"women": [2, 3], "men": [0, 1], "older": [1, 3], "younger": [0, 2],
                 "YM": [0], "OM": [1], "YF": [2], "OF": [3]}
SKEWED_NAMES = {"women": "Women's hospital", "men": "Men's / veterans' hospital", "older": "Geriatric centre",
                "younger": "Young adults' clinic", "YM": "Younger men only", "OM": "Older men only",
                "YF": "Younger women only", "OF": "Older women only"}
RANDOM = ["random_one_skewed"]
TARGETS = {"controlled_even": 0.05, "controlled_mild": 0.20,
           "controlled_moderate": 0.35, "controlled_severe": 0.50}


def split_counts(n, shares):
    c = np.floor(np.asarray(shares) * n).astype(int)
    c[np.argmax(shares)] += n - c.sum()
    return c


def assign_by_shares(pat, shares_per_cell, rng):
    """shares_per_cell[(z, y)] = 6 institution shares for that cell."""
    out = np.zeros(len(pat), int)
    for (z, y), q in shares_per_cell.items():
        idx = rng.permutation(np.where((pat.cohort.values == z) & (pat.label.values == y))[0])
        start = 0
        for k, c in enumerate(split_counts(len(idx), q), start=1):
            out[idx[start:start + c]] = k
            start += c
    return out


def train_tables(pat, client):
    """{client: (4, 2) training counts}"""
    tr = pat.split.values == "train"
    t = {}
    for k in range(1, N_CLIENTS + 1):
        m = tr & (client == k)
        t[k] = np.array([[np.sum(m & (pat.cohort.values == z) & (pat.label.values == y)) for y in (0, 1)]
                         for z in range(N_COHORTS)], float)
    return t


def feasible(pat, client, min_inst, min_train, min_size):
    if np.bincount(client, minlength=N_CLIENTS + 1)[1:].min() < min_size:
        return False
    t = train_tables(pat, client)
    for z in range(N_COHORTS):
        if sum(t[k][z].sum() >= min_train for k in t) < min_inst:
            return False
    return True


def realistic(pat, rng):
    shares = {}
    for z, y in CELLS:
        w = np.array([REALISTIC[k][1][z] * (REALISTIC[k][2] if y else 1.0) for k in range(1, N_CLIENTS + 1)])
        shares[(z, y)] = w / w.sum()
    return assign_by_shares(pat, shares, rng)


def demographic(pat, lam, rng):
    """Every cohort's records (MI and normal alike) split over institutions in
    proportion to that institution's cohort weight."""
    shares = {}
    for z, y in CELLS:
        w = np.array([(1 - lam) * 0.25 + lam * SPECIALISED[k][1][z] / max(sum(SPECIALISED[k][1]), 1e-9)
                      for k in range(1, N_CLIENTS + 1)])
        shares[(z, y)] = w / w.sum()
    return assign_by_shares(pat, shares, rng)


def random_split(pat, rng, skewed_group=None):
    """Each patient goes to an institution chosen uniformly at random.

    With skewed_group, institution 1 only takes patients from that group: it
    receives a random fraction f of the group, with f set so that its expected
    size equals the others' (N / 6), capped at the whole group. Everyone else
    (the rest of the group and all other patients) is spread uniformly at random
    over institutions 2-6. MI and normal records follow the patients, so each
    institution keeps its groups' natural MI rates."""
    n = len(pat)
    if skewed_group is None:
        return rng.integers(1, N_CLIENTS + 1, size=n)
    in_group = np.isin(pat.cohort.values, SKEWED_GROUPS[skewed_group])
    f = min(1.0, n / N_CLIENTS / max(in_group.sum(), 1))
    out = rng.integers(2, N_CLIENTS + 1, size=n)
    out[in_group & (rng.random(n) < f)] = 1
    return out


def controlled(pat, rng, targets, draws, min_inst, min_train, min_size):
    """Random Dirichlet splits over a range of concentrations; keep, for each
    target, the feasible draw whose mean joint TVD is closest to it."""
    best = {name: (np.inf, None, None) for name in targets}
    for _ in range(draws):
        alpha = float(np.exp(rng.uniform(np.log(0.08), np.log(500))))
        shares = {c: rng.dirichlet(np.full(N_CLIENTS, alpha)) for c in CELLS}
        client = assign_by_shares(pat, shares, rng)
        if not feasible(pat, client, min_inst, min_train, min_size):
            continue
        tv = mean_tvds(train_tables(pat, client))[0]
        for name, target in targets.items():
            if abs(tv - target) < best[name][0]:
                best[name] = (abs(tv - target), client, alpha)
    for name, (err, client, alpha) in best.items():
        if client is None:
            raise RuntimeError(f"no feasible draw for {name}; relax --min-train or --min-institutions")
    return {name: (client, alpha) for name, (_, client, alpha) in best.items()}


def summarise(rec, names):
    rows = []
    for k in range(1, N_CLIENTS + 1):
        c = rec[rec.client_id == k]
        r = {"client_id": k, "institution": names[k], "records": len(c),
             "train": int((c.split == "train").sum()), "val": int((c.split == "val").sum()),
             "test": int((c.split == "test").sum()), "pct_MI": round(100 * c.label.mean(), 1)}
        for z, cn in enumerate(COHORTS):
            r[f"pct_{cn}"] = round(100 * (c.cohort == z).mean(), 1)
        for z, cn in enumerate(COHORTS):
            cz = c[c.cohort == z]
            r[f"MI_rate_{cn}"] = round(100 * cz.label.mean(), 1) if len(cz) else None
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--draws", type=int, default=3000, help="random splits tried for the controlled designs")
    ap.add_argument("--min-institutions", type=int, default=3)
    ap.add_argument("--min-train", type=int, default=40, help="training records per cohort at those institutions")
    ap.add_argument("--min-size", type=int, default=150, help="minimum records per institution")
    ap.add_argument("--all-designs", action="store_true",
                    help="also write the earlier designs (realistic, controlled_*, demo_*)")
    ap.add_argument("--skewed-group", default="women", choices=list(SKEWED_GROUPS),
                    help="who the one skewed institution in random_one_skewed takes")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    rec = pd.read_csv(os.path.join(a.data, "records.csv"))
    pat = (rec.sort_values("ecg_id").groupby("patient_id")
              .agg(cohort=("cohort", "first"), label=("label", "max"), split=("split", "first")).reset_index())

    designs = {}
    if a.all_designs:
        designs["realistic"] = (realistic(pat, rng), None, {k: v[0] for k, v in REALISTIC.items()})
        for name, (client, alpha) in controlled(pat, rng, TARGETS, a.draws, a.min_institutions,
                                                a.min_train, a.min_size).items():
            designs[name] = (client, alpha, {k: f"Institution {k}" for k in range(1, N_CLIENTS + 1)})
        drng = np.random.default_rng(a.seed + 1000)        # separate stream: earlier designs are unchanged
        for name, lam in DEMOGRAPHIC.items():
            names = {k: (SPECIALISED[k][0] if lam >= 1 else f"Institution {k}") for k in range(1, N_CLIENTS + 1)}
            designs[name] = (demographic(pat, lam, drng), None, names)
    rrng = np.random.default_rng(a.seed + 2000)        # separate stream again
    designs["random_one_skewed"] = (random_split(pat, rrng, a.skewed_group), None,
                                    {1: SKEWED_NAMES[a.skewed_group],
                                     **{k: f"Institution {k}" for k in range(2, N_CLIENTS + 1)}})

    out_root = os.path.join(a.data, "partitions")
    md = ["# Partitions", "",
          f"{len(rec)} ECGs ({rec.label.sum()} MI, {(rec.label == 0).sum()} normal), "
          f"{rec.patient_id.nunique()} patients, 6 institutions per design.", "",
          "TVD is measured on training records, from 0 (every institution has the pooled mix) to 1.", "",
          "| Design | Mean TVD joint (cohort x diagnosis) | Mean TVD demographic | Mean TVD diagnosis |",
          "|---|---|---|---|"]
    config = {"seed": a.seed, "min_institutions": a.min_institutions, "min_train": a.min_train,
              "realistic": {k: {"name": v[0], "cohort_weights": dict(zip(COHORTS, v[1])), "mi_factor": v[2]}
                            for k, v in REALISTIC.items()}, "controlled": {},
              "random_one_skewed": {"skewed_institution": 1, "skewed_group": a.skewed_group,
                                    "cohorts": [COHORTS[z] for z in SKEWED_GROUPS[a.skewed_group]]}}
    sections = []
    for name, (client, alpha, names) in designs.items():
        pmap = dict(zip(pat.patient_id, client))
        d = rec.assign(client_id=rec.patient_id.map(pmap))
        assert d.client_id.between(1, N_CLIENTS).all()
        assert d.groupby("patient_id").client_id.nunique().max() == 1
        dd = os.path.join(out_root, name)
        os.makedirs(dd, exist_ok=True)
        d[["ecg_id", "patient_id", "client_id"]].to_csv(os.path.join(dd, "assignment.csv"), index=False)
        s = summarise(d, names)
        s.to_csv(os.path.join(dd, "summary.csv"), index=False)
        tv = mean_tvds(train_tables(pat, client))
        md.append(f"| {name} | {tv[0]:.3f} | {tv[1]:.3f} | {tv[2]:.3f} |")
        if alpha is not None:
            config["controlled"][name] = {"target_tvd": TARGETS[name], "dirichlet_alpha": alpha,
                                          "mean_tvd_joint": tv[0]}
        cols = ["client_id", "institution", "records", "train", "val", "test", "pct_MI"] + \
               [f"pct_{c}" for c in COHORTS] + [f"MI_rate_{c}" for c in COHORTS]
        sections += ["", f"## {name}", "",
                     "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        sections += ["| " + " | ".join("—" if pd.isna(v) else str(v) for v in r) + " |"
                     for r in s[cols].itertuples(index=False)]
        print(f"\n== {name}  (mean TVD joint {tv[0]:.3f}, demographic {tv[1]:.3f}, diagnosis {tv[2]:.3f})")
        print(s[cols].to_string(index=False))
    md += ["", "Columns: pct_<cohort> = share of the institution's records in that cohort; "
           "MI_rate_<cohort> = % MI within that cohort at that institution.", "",
           "Cohorts: " + ", ".join(f"{c} = {COHORT_NAMES[c]}" for c in COHORTS)] + sections
    with open(os.path.join(out_root, "overview.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out_root, "partition_config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(f"\nwrote {out_root}/<design>/assignment.csv, summary.csv and {out_root}/overview.md")


if __name__ == "__main__":
    main()
