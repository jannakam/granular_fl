"""
STEPS 2-5 — Federated training with cohort skew and contribution measurement.

    python step2_5_federated.py --design realistic --backend torch

  Step 2  each institution counts its training records per cohort x diagnosis;
          the server receives only noisy secure totals -> data share, MI rate, TVD
  Step 3  FedAvg: each round every institution trains the CNN on its own data,
          sends a masked update; the server applies the securely summed update
  Step 4  after each round, each institution scores every cohort's alignment
          with the global update: sum over the cohort's records of
          -grad L_i(start-of-round model) . (global update), securely summed
          over institutions and rounds -> contribution share, pull, gap
  Step 5  secure aggregation for everything sent; DP noise on every
          measurement; minimum cohort size; --measure-every to measure less often

Inputs   data/ and data/partitions/<design>/ (Step 1)
Outputs  results/<design>/<backend>_seed<s>/
           federated.json     every released quantity, per noise level, plus
                              simulation-only checks ("oracle_test")
           federated.md       readable report
           rounds.csv         per round: update size, per-cohort contribution,
                              validation AUROC (simulation-only monitor)
           global_model.pt/.npy   final global model
"""
import argparse, json, os, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl.cli import add_common, make_backend, run_dir
from cohort_fl.data import load_design
from cohort_fl.protocol import Config, run_protocol
from cohort_fl import report


def main():
    ap = add_common(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--local-epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--noise", type=float, default=5.0, help="DP noise multiplier (0 = no noise)")
    ap.add_argument("--noise-sweep", default="0,2,10", help="extra noise levels released in parallel; '' for none")
    ap.add_argument("--clip", type=float, default=None, help="per-record bound; set from check_setup.py --calibrate")
    ap.add_argument("--min-institutions", type=int, default=3)
    ap.add_argument("--min-records", type=int, default=30)
    ap.add_argument("--measure-every", type=int, default=1)
    ap.add_argument("--monitor-every", type=int, default=5)
    a = ap.parse_args()

    backend = make_backend(a)
    d = backend.defaults
    cfg = Config(design=a.design, backend=a.backend, seed=a.seed, rounds=a.rounds,
                 local_epochs=a.local_epochs or d["local_epochs"], lr=a.lr or d["lr"],
                 batch_size=a.batch_size or d["batch_size"], noise=a.noise,
                 noise_sweep=[float(x) for x in a.noise_sweep.split(",") if x.strip()],
                 clip=a.clip or d["clip"], min_institutions=a.min_institutions, min_records=a.min_records,
                 measure_every=a.measure_every, monitor_every=a.monitor_every)
    if a.clip is None and a.backend == "torch":
        print(f"note: using the default --clip {cfg.clip}. Run `python check_setup.py --calibrate` once and pass "
              "the suggested value to every run, so all runs use the same bound.")
    print(f"loading {a.design} ...")
    clients = load_design(a.design, backend, a.data)
    print("institutions: " + ", ".join(f"{k}: {len(c['train']['y'])} train" for k, c in clients.items()))

    res, w, _ = run_protocol(cfg, clients, backend)

    out = run_dir(a)
    with open(os.path.join(out, "federated.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    with open(os.path.join(out, "federated.md"), "w") as f:
        f.write(report.federated(res))
    pd.DataFrame(res["rounds"]).to_csv(os.path.join(out, "rounds.csv"), index=False)
    backend.save(w, os.path.join(out, "global_model"))
    print(f"\nglobal model test AUROC {res['oracle_test']['auroc']:.3f}  "
          f"({res['train_seconds'] / 60:.1f} min)\nwrote {out}/federated.json, federated.md, rounds.csv, global_model")


if __name__ == "__main__":
    main()
