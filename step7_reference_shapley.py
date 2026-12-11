"""
STEP 7 — Validate the contribution estimates against reference Shapley values.

    python step7_reference_shapley.py --design realistic --backend torch

Run after step2_5_federated.py with the same --design/--backend/--seed: it
reads that run's settings, retrains the federated model on the 14 non-trivial
combinations of cohorts (the empty one is the untrained model, the full one is
the run's own model), and computes exact cohort Shapley values. This is the
expensive step: about 7x the training time of the federated run.

Inputs   results/<design>/<backend>_seed<s>/federated.json and global_model.npy
Outputs  same folder:
           coalitions.csv     validation loss / AUROC (overall and per cohort) of each coalition
           validation.json    reference Shapley values and the comparison at every noise level
           validation.md      readable report
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl.cli import add_common, make_backend, run_dir
from cohort_fl.cohorts import COHORTS
from cohort_fl.data import load_design
from cohort_fl.ground_truth import coalition_values, compare
from cohort_fl.protocol import Config
from cohort_fl import report


def main():
    ap = add_common(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--verify-full", action="store_true",
                    help="also retrain the all-cohort model and check it matches the federated run")
    a = ap.parse_args()
    out = run_dir(a)
    path = os.path.join(out, "federated.json")
    if not os.path.exists(path):
        sys.exit(f"{path} not found: run step2_5_federated.py with the same --design/--backend/--seed first")
    fed = json.load(open(path))
    cfg = Config(**fed["config"])

    backend = make_backend(a)
    print(f"loading {a.design} ...")
    clients = load_design(a.design, backend, a.data)
    w_full = np.load(os.path.join(out, "global_model.npy"))
    values = coalition_values(cfg, clients, backend, fed["pos_weight"], w_full, a.verify_full)
    cmp = compare(fed, values)

    pd.DataFrame([{"coalition": "+".join(COHORTS[z] for z in S) or "(none)", "val_loss": v["val_loss"],
                   "val_auroc": v["val_auroc"], **{f"val_loss_{COHORTS[z]}": v["val_loss_cohort"][z] for z in range(4)}}
                  for S, v in values.items()]).to_csv(os.path.join(out, "coalitions.csv"), index=False)
    cmp["oracle_test"] = fed["oracle_test"]
    with open(os.path.join(out, "validation.json"), "w") as f:
        json.dump(cmp, f, indent=1, default=float)
    with open(os.path.join(out, "validation.md"), "w") as f:
        f.write(report.validation(fed, cmp, values, fed["oracle_test"]))
    m = cmp["levels"][f"{float(fed['main_noise']):g}"]["estimate_vs_shapley"]
    print(f"\nestimate vs reference at the operational noise level: same ranking {m['same_order']}, "
          f"Kendall tau {m['kendall_tau']:.2f}, mean share error {100 * m['mean_abs_error']:.1f} pts")
    print(f"wrote {out}/coalitions.csv, validation.json, validation.md")


if __name__ == "__main__":
    main()
