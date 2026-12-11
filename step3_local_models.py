"""
STEP 3 (local part) — Train the local model at each institution on its own data only.

    python step3_local_models.py --design realistic --backend torch

No federation: each institution trains the CNN (cohort_fl/model.py) on its own
training records, as it would before joining. A "pooled" model trained on all
institutions' records together is added as the centralised reference that
federated training should approach. Shows what each institution's skewed
data teaches on its own, and how well its model serves each cohort.

Inputs   data/records.csv, data/signals_100hz.npz, data/partitions/<design>/
Outputs  results/<design>/<backend>_seed<s>/
           local_models.csv     one row per (model, cohort): n, sensitivity,
                                specificity, AUROC on all institutions' test records
           local_models.md      readable table
           local_models/<institution>.pt/.npy   trained weights
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl.cli import add_common, make_backend, run_dir
from cohort_fl.cohorts import COHORTS, COHORT_NAMES
from cohort_fl.data import load_design, pooled
from cohort_fl.metrics import auroc
from cohort_fl.protocol import oracle_eval


def main():
    ap = add_common(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--epochs", type=int, default=10, help="local training epochs")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--institution", type=int, default=None, help="train only this institution (1-6)")
    ap.add_argument("--no-pooled", action="store_true", help="skip the centralised reference model")
    a = ap.parse_args()

    backend = make_backend(a)
    lr = a.lr or backend.defaults["lr"]
    bs = a.batch_size or backend.defaults["batch_size"]
    print(f"loading {a.design} ...")
    clients = load_design(a.design, backend, a.data)
    test_all = pooled(clients, "test")
    out_dir = run_dir(a)
    os.makedirs(os.path.join(out_dir, "local_models"), exist_ok=True)

    models = [k for k in clients if a.institution in (None, k)]
    if not a.no_pooled and a.institution is None:
        models.append("pooled")
    rows, md = [], []
    for m in models:
        tr = pooled(clients, "train") if m == "pooled" else clients[m]["train"]
        own_test = test_all if m == "pooled" else clients[m]["test"]
        n_pos = tr["y"].sum()
        backend.pos_weight = round(float((len(tr["y"]) - n_pos) / max(n_pos, 1)), 1)
        rng = np.random.default_rng([a.seed, 99, 0 if m == "pooled" else m])
        w = backend.init(a.seed, tr["X"].reshape(len(tr["X"]), -1).shape[1])
        t0 = time.time()
        w = backend.train_local(w, tr["X"], tr["y"], a.epochs, lr, bs, rng)
        name = "pooled (centralised)" if m == "pooled" else f"institution {m}"
        own = auroc(own_test["y"], backend.predict_proba(w, own_test["X"]))
        ev = oracle_eval(backend, w, test_all)
        print(f"{name:<22} {len(tr['y']):>5} train records, {time.time() - t0:5.0f}s | "
              f"AUROC own test {own:.3f}, all institutions {ev['auroc']:.3f} | "
              + "  ".join(f"{c} {ev['cohorts'][c]['auroc']:.3f}" for c in COHORTS))
        backend.save(w, os.path.join(out_dir, "local_models", str(m)))
        rows.append({"model": m, "cohort": "all", "n_train": len(tr["y"]), "auroc_own_test": own,
                     "auroc": ev["auroc"], "sensitivity": None, "specificity": None})
        for c in COHORTS:
            e = ev["cohorts"][c]
            rows.append({"model": m, "cohort": c, "n_train": int(np.sum(tr["cohort"] == COHORTS.index(c))),
                         "auroc_own_test": None, "auroc": e["auroc"],
                         "sensitivity": e["sensitivity"], "specificity": e["specificity"]})
        md.append(f"| {name} | {len(tr['y'])} | {100 * tr['y'].mean():.0f}% | {own:.3f} | {ev['auroc']:.3f} | "
                  + " | ".join(f"{ev['cohorts'][c]['auroc']:.3f} ({100 * ev['cohorts'][c]['sensitivity']:.0f}% / "
                               f"{100 * ev['cohorts'][c]['specificity']:.0f}%)" for c in COHORTS) + " |")

    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "local_models.csv"), index=False)
    hdr = ["Model", "Train records", "MI", "AUROC own test", "AUROC all test"] + \
          [f"{COHORT_NAMES[c]} AUROC (sens / spec)" for c in COHORTS]
    with open(os.path.join(out_dir, "local_models.md"), "w") as f:
        f.write(f"# Local models — {a.design} ({a.backend}, seed {a.seed}, {a.epochs} epochs)\n\n"
                "Each institution trained alone on its own records; evaluated on its own test records and on "
                "all institutions' test records (simulation-only), per cohort. Sensitivity/specificity at threshold 0.5.\n\n"
                "| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n" + "\n".join(md) + "\n")
    print(f"\nwrote {out_dir}/local_models.csv, local_models.md and local_models/")


if __name__ == "__main__":
    main()
