"""
STEP 6 — Attack the secure aggregation and the contribution measurement.

    python step6_attacks.py --design realistic --backend torch --clip <value>
    python step6_attacks.py --backend numpy --synthetic --design realistic       # seconds, no data needed

Five bad actors (details in cohort_fl/attacks.py and docs/simulation_model.md):

  A1  server + colluding institutions   -> what the server learns as collusion grows,
                                          and how much DP noise is left
  A2  server lying about dropouts       -> pairwise-only masking vs double masking,
                                          threshold t, colluders, split view
  A3  demographic inference             -> cohort and MI mix read from one leaked update
  A4  dishonest institution             -> inflates one cohort's contribution share
  A5  poisoning institution             -> flips one cohort's labels; who gets blamed?

Outputs  results/attacks/<design>/<backend>[-synthetic]_seed<s>/attacks.json, attacks.md
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl.cli import DESIGNS, add_data_source, load_clients, make_backend
from cohort_fl.cohorts import COHORTS, N_COHORTS
from cohort_fl import attacks as A
from cohort_fl.contribution import init_model, set_class_weight
from cohort_fl.protocol import Config, run_protocol
from cohort_fl.scenarios import flip_labels


def pct(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


def shares(res, z):
    return res["levels"][f"{float(z):g}"]["step4"]["contribution_share"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", default="realistic", choices=DESIGNS)
    ap.add_argument("--backend", default="torch", choices=["torch", "numpy"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--noise", type=float, default=5.0)
    ap.add_argument("--clip", type=float, default=None)
    ap.add_argument("--victim", type=int, default=2, help="institution targeted in A1-A2 (2 = women's hospital)")
    ap.add_argument("--liar", type=int, default=5, help="dishonest institution in A4")
    ap.add_argument("--inflate", default="YF", choices=COHORTS, help="cohort the liar inflates in A4")
    ap.add_argument("--poisoner", type=int, default=1, help="institution that flips labels in A5")
    ap.add_argument("--poison", default="OM", choices=COHORTS, help="cohort whose labels it flips in A5")
    ap.add_argument("--poison-frac", type=float, default=0.5)
    ap.add_argument("--skip-training", action="store_true", help="only A1-A3 (no full federated runs)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default=None)
    add_data_source(ap)
    a = ap.parse_args()

    backend = make_backend(a)
    d = backend.defaults
    cfg = Config(design=a.design, backend=a.backend, seed=a.seed, rounds=a.rounds, local_epochs=d["local_epochs"],
                 lr=d["lr"], batch_size=d["batch_size"], noise=a.noise, noise_sweep=[0.0],
                 clip=a.clip or d["clip"], monitor_every=0)
    clients = load_clients(a, backend)
    set_class_weight(backend, clients)
    ids = sorted(clients)
    w0 = init_model(backend, clients, a.seed)
    t0 = time.time()
    out = {"design": a.design, "backend": a.backend, "synthetic": a.synthetic, "seed": a.seed, "config": vars(a)}

    # A1
    n_rel = a.rounds + 3
    out["A1_collusion"] = A.collusion(cfg, clients, backend, w0, a.victim, a.noise, n_rel)
    print("A1 done")
    # A2
    vec = {k: np.concatenate([len(clients[k]["train"]["y"]) * A.local_update(cfg, clients, backend, k, w0),
                              [len(clients[k]["train"]["y"])]]) for k in ids}
    rows, honest_ok = A.dropout_table(ids, a.victim, vec)
    out["A2_dropout_lie"] = {"rows": rows, "honest_dropout_recovery_correct": honest_ok}
    print("A2 done")
    # A3
    out["A3_demographic_inference"] = A.demographic_inference(cfg, clients, backend, w0)
    print("A3 done")

    if not a.skip_training:
        quiet = lambda *_: None
        honest, _, _ = run_protocol(cfg, clients, backend, log=quiet)
        print("honest federated run done")
        tz = COHORTS.index(a.inflate)
        a4 = {"honest": {"share_noise0": shares(honest, 0), f"share_noise{a.noise:g}": shares(honest, a.noise)}}
        for mode in ("in_range", "scale", "zero_others"):
            r, _, _ = run_protocol(cfg, clients, backend, log=quiet,
                                   institution_cls={a.liar: A.dishonest(tz, mode)})
            a4[mode] = {"share_noise0": shares(r, 0), f"share_noise{a.noise:g}": shares(r, a.noise),
                        "test_auroc": r["oracle_test"]["auroc"]}
            print(f"A4 {mode} done")
        out["A4_dishonest_institution"] = a4
        pz = COHORTS.index(a.poison)
        pc = flip_labels(clients, pz, a.poison_frac, institutions=[a.poisoner])
        r, _, _ = run_protocol(cfg, pc, backend, log=quiet)
        out["A5_poisoning"] = {
            "honest_share": shares(honest, 0), "poisoned_share": shares(r, 0),
            "honest_test_auroc": {c: honest["oracle_test"]["cohorts"][c]["auroc"] for c in COHORTS},
            "poisoned_test_auroc": {c: r["oracle_test"]["cohorts"][c]["auroc"] for c in COHORTS},
            "honest_overall_auroc": honest["oracle_test"]["auroc"], "poisoned_overall_auroc": r["oracle_test"]["auroc"]}
        print("A5 done")
    out["seconds"] = time.time() - t0

    od = os.path.join(a.results, "attacks", a.design, f"{a.backend}{'-synthetic' if a.synthetic else ''}_seed{a.seed}")
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "attacks.json"), "w"), indent=1, default=float)
    md = report(out, a)
    open(os.path.join(od, "attacks.md"), "w").write(md)
    print(md)
    print(f"wrote {od}/attacks.json, attacks.md")


def report(o, a):
    L = [f"# Step 6 — attacks ({o['design']}, {o['backend']}{', synthetic data' if o['synthetic'] else ''}, seed {o['seed']})", "",
         "Secure aggregation on main is honest-but-curious pairwise masking. These tests give the server, or one "
         "institution, bad intentions.", "",
         f"## A1 Server colluding with institutions (victim: institution {a.victim})", "",
         "The FedAvg updates carry no DP noise, so whatever the colluders strip away is exposed exactly. "
         "The contribution measurements keep only the honest institutions' share of the noise.", "",
         "| Colluders | Honest left | Cosine(learned, victim update) | Victim exposed | Noise multiplier left | ε (measurements) |",
         "|---|---|---|---|---|---|"]
    for r in o["A1_collusion"]:
        L.append(f"| {r['colluders']} | {r['honest_left']} | {r['cosine_with_victim_update']:.2f} | "
                 f"{'**yes**' if r['victim_exposed'] else 'no'} | {r['measurement_noise_multiplier']:.2f} | "
                 f"{r['epsilon_measurements']:.1f} |")
    a2 = o["A2_dropout_lie"]
    L += ["", f"## A2 Server lies that institution {a.victim} dropped out", "",
          f"Honest dropout recovery reproduces the true sum: {a2['honest_dropout_recovery_correct']}.", "",
          "| Masking | Threshold t | Colluders | Split view | Got pair seeds | Got self mask | Victim update read |",
          "|---|---|---|---|---|---|---|"]
    for r in a2["rows"]:
        L.append(f"| {r['masking']} | {r['threshold_t']} | {r['colluders']} | {'yes' if r['split_view'] else 'no'} | "
                 f"{'yes' if r['pair_seeds'] else 'no'} | {'yes' if r['self_mask'] else 'no'} | "
                 f"{'**yes**' if r['victim_update_recovered'] else 'no'} |")
    L += ["", "## A3 What one leaked update reveals about an institution", "",
          "The server matches the update against shadow updates it computes on public data (here the pooled "
          "validation records), one per cohort × diagnosis cell. Baseline: guessing the pooled mix. Lower TVD = closer.", "",
          "| Institution | Records (sent in clear) | True cohort mix YM/OM/YF/OF | Inferred | TVD attack | TVD guess | True MI rate | Inferred |",
          "|---|---|---|---|---|---|---|---|"]
    for r in o["A3_demographic_inference"]:
        f = lambda v: "/".join(f"{100 * x:.0f}" for x in v)
        L.append(f"| {r['institution']} | {r['records_in_clear']} | {f(r['true_cohort_mix'])} | {f(r['inferred_cohort_mix'])} | "
                 f"{r['tvd_cohort_attack']:.2f} | {r['tvd_cohort_guess_pooled']:.2f} | {pct(r['true_mi_rate'])} | {pct(r['inferred_mi_rate'])} |")
    if "A4_dishonest_institution" in o:
        a4 = o["A4_dishonest_institution"]
        nk = f"share_noise{a.noise:g}"
        L += ["", f"## A4 Institution {a.liar} inflates {a.inflate}'s contribution", "",
              "| Report | " + " | ".join(f"{c} (no noise)" for c in COHORTS) + f" | {a.inflate} at noise {a.noise:g} |",
              "|---|" + "---|" * (N_COHORTS + 1)]
        tz = COHORTS.index(a.inflate)
        for k, v in a4.items():
            L.append(f"| {k} | " + " | ".join(pct(x) for x in v["share_noise0"]) + f" | {pct(v[nk][tz])} |")
        L += ["", "`in_range` keeps every per-record value inside the clip bound, so no range check or proof "
              "would flag it; the server only sees the securely summed total."]
        p = o["A5_poisoning"]
        L += ["", f"## A5 Institution {a.poisoner} flips {100 * a.poison_frac:.0f}% of its {a.poison} labels", "",
              "| Cohort | Contribution share honest | poisoned | Test AUROC honest | poisoned |", "|---|---|---|---|---|"]
        for z, c in enumerate(COHORTS):
            L.append(f"| {c} | {pct(p['honest_share'][z])} | {pct(p['poisoned_share'][z])} | "
                     f"{p['honest_test_auroc'][c]:.3f} | {p['poisoned_test_auroc'][c]:.3f} |")
        L += ["", f"Overall test AUROC {p['honest_overall_auroc']:.3f} → {p['poisoned_overall_auroc']:.3f}. "
              "Contribution is reported per cohort, so the damage done by one institution shows up as a drop in "
              f"{a.poison}'s contribution: the demographic group is blamed for the institution's behaviour."]
    L += ["", f"Run time {o['seconds'] / 60:.1f} min."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
