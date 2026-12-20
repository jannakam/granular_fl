"""
ABLATIONS: does the group contribution result depend on choices we made?

    python exp_ablation.py --backend numpy --design random_one_skewed --seeds 0 1 2 3 4 --data data_full

Repeats the exact group Shapley measurement (16 coalitions per seed) with one
choice changed at a time, on the same hospitals and records:

  age split   groups split at 50 or 60 instead of 55
  rounds      15 or 60 FedAvg rounds instead of 30
  epochs      2 local epochs per round instead of 1
  lr          learning rate halved or doubled

Outputs  results/ablation/<design>/<backend>/ablation.json, ablation.md
"""
import argparse, copy, json, os, sys, time
from dataclasses import replace
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl.cli import DESIGNS, add_data_source, backend_config, load_clients, make_backend
from cohort_fl.cohorts import COHORTS
from cohort_fl import contribution as C


def regroup(clients, records, split):
    """Reassign every record's group with the age split at `split`."""
    r = records.set_index("ecg_id")
    out = copy.deepcopy(clients)
    for c in out.values():
        for part in ("train", "val", "test"):
            ids = c[part]["ecg_id"]
            sex, age = r.loc[ids, "sex"].to_numpy(), r.loc[ids, "age"].to_numpy()
            old = (age >= split).astype(int)
            c[part]["cohort"] = np.where(sex == 0, np.where(old, 1, 0), np.where(old, 3, 2)).astype(np.int64)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", default="random_one_skewed", choices=DESIGNS)
    ap.add_argument("--backend", default="numpy", choices=["torch", "numpy"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default=None)
    add_data_source(ap)
    a = ap.parse_args()

    backend = make_backend(a)
    base_cfg = backend_config(a, backend, a.rounds)
    clients = load_clients(a, backend)
    records = pd.read_csv(os.path.join(a.data, "records.csv"))
    settings = [("baseline (age split 55, 30 rounds, 1 epoch)", clients, base_cfg)]
    for s in (50, 60):
        settings.append((f"age split {s}", regroup(clients, records, s), base_cfg))
    for r in (15, 60):
        settings.append((f"{r} rounds", clients, replace(base_cfg, rounds=r)))
    settings.append(("2 local epochs", clients, replace(base_cfg, local_epochs=2)))
    for f in (0.5, 2.0):
        settings.append((f"learning rate x{f:g}", clients, replace(base_cfg, lr=base_cfg.lr * f)))

    res, t0 = {"design": a.design, "backend": a.backend, "seeds": a.seeds, "settings": []}, time.time()
    ref = None
    for name, cl, cfg in settings:
        C.set_class_weight(backend, cl)
        ds = C.data_share(cl)
        t = C.coalition_table(cfg, cl, backend, a.seeds, log=lambda *_: None)
        s = C.shapley_summary(t, "loss")
        perf = float(np.mean(t[C.ALL]["auroc"]))
        row = {"name": name, "data_share": ds.tolist(), "share": s["share"].tolist(),
               "share_ci": [x.tolist() for x in s["share_ci"]], "pull": (s["share"] / ds).tolist(),
               "v_all_loss": float(np.mean(t[C.ALL]["loss"])), "v_all_auroc_gain": perf}
        if ref is None:
            ref = s["share"]
        row.update({"vs_baseline": C.agreement(s["share"], ref)})
        res["settings"].append(row)
        print(f"{name}: shares {np.round(100 * s['share'], 1)} pulls {np.round(s['share'] / ds, 2)}", flush=True)
    res["seconds"] = time.time() - t0
    out = os.path.join(a.results, "ablation", a.design, a.backend)
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "ablation.json"), "w"), indent=1, default=float)
    L = [f"# Ablations — {a.design} ({a.backend}), seeds {a.seeds}", "",
         "| Setting | " + " | ".join(f"{c} share (95% CI)" for c in COHORTS) + " | YF pull | Same ranking as baseline |",
         "|---|---|---|---|---|---|---|"]
    for r in res["settings"]:
        cells = [f"{100 * x:.1f} ({100 * lo:.1f}, {100 * hi:.1f})" for x, lo, hi in
                 zip(r["share"], r["share_ci"][0], r["share_ci"][1])]
        L.append(f"| {r['name']} | " + " | ".join(cells) + f" | {r['pull'][2]:.2f} | "
                 f"{'yes' if r['vs_baseline']['same_ranking'] else 'no'} |")
    L += ["", "Data shares per setting are in ablation.json (the age split changes them).",
          f"Run time {res['seconds'] / 60:.1f} min."]
    open(os.path.join(out, "ablation.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
