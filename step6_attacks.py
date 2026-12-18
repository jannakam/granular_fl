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
  A6  membership inference              -> from the released global model alone: was this
                                          patient's ECG used in training? (per cohort)
  A7  mitigation: DP on the updates     -> clip + institution-level noise on every update;
                                          re-runs A3 and A6 and reports the AUROC cost
  A8  honest dropouts                   -> double masking's purpose: exact sums with missing
                                          institutions, aborted rounds, cryptographic overhead

Secure aggregation is double masking (cohort_fl/secagg.py, Bonawitz et al. 2017) with
threshold t = floor(2K/3) + 1 unless --threshold is given.

    python step6_attacks.py --backend torch --design demo_severe --clip 1.2 --only A6 A7

Outputs  results/attacks/<design>/<backend>[-synthetic]_seed<s>/attacks.json, attacks.md
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl.cli import DESIGNS, add_data_source, load_clients, make_backend
from cohort_fl.cohorts import COHORTS, N_COHORTS
from cohort_fl import attacks as A
from dataclasses import replace
from cohort_fl.contribution import init_model, set_class_weight, train_fedavg
from cohort_fl.data import pooled
from cohort_fl.protocol import Config, oracle_eval, run_protocol
from cohort_fl.scenarios import flip_labels


def pct(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


def shares(res, z):
    return res["levels"][f"{float(z):g}"]["step4"]["contribution_share"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", default="random_one_skewed", choices=DESIGNS)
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
    ap.add_argument("--a5-shapley-seeds", nargs="+", type=int, default=None,
                    help="A5: also measure cohort Shapley contributions (16 retrained coalitions per seed), honest vs poisoned")
    ap.add_argument("--skip-training", action="store_true", help="only A1-A3 (no full federated runs)")
    ap.add_argument("--only", nargs="+", default=None, choices=["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"],
                    help="run only these attacks (default: all)")
    ap.add_argument("--update-noise", nargs="+", type=float, default=[0.0, 0.5, 1.0, 2.0],
                    help="A7: noise multipliers on the updates (0 = clipping only)")
    ap.add_argument("--update-clip", type=float, default=None, help="A7: update norm bound (default: median first-round norm)")
    ap.add_argument("--threshold", type=int, default=0, help="Shamir threshold t (0 = floor(2K/3) + 1)")
    ap.add_argument("--dropout-rates", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.3], help="A8 dropout rates")
    ap.add_argument("--dropout-thresholds", nargs="+", type=int, default=[4, 5], help="A8 thresholds t")
    ap.add_argument("--out-suffix", default="", help="appended to the output folder name (keeps earlier results)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default=None)
    add_data_source(ap)
    a = ap.parse_args()

    backend = make_backend(a)
    d = backend.defaults
    cfg = Config(design=a.design, backend=a.backend, seed=a.seed, rounds=a.rounds, local_epochs=d["local_epochs"],
                 lr=d["lr"], batch_size=d["batch_size"], noise=a.noise, noise_sweep=[0.0],
                 clip=a.clip or d["clip"], monitor_every=0, secagg_threshold=a.threshold)
    clients = load_clients(a, backend)
    set_class_weight(backend, clients)
    ids = sorted(clients)
    w0 = init_model(backend, clients, a.seed)
    t0 = time.time()
    out = {"threshold_t": a.threshold or A.t_default(len(ids)), "n_institutions": len(ids), "design": a.design, "backend": a.backend, "synthetic": a.synthetic, "seed": a.seed, "config": vars(a)}

    want = lambda x: (a.only is None and not (a.skip_training and x in ("A4", "A5", "A6", "A7", "A8"))) or (a.only and x in a.only)
    # A1
    if want("A1"):
        n_rel = a.rounds + 3
        out["A1_collusion"] = A.collusion(cfg, clients, backend, w0, a.victim, a.noise, n_rel)
        print("A1 done")
    # A2
    if want("A2"):
        vec = {k: np.concatenate([len(clients[k]["train"]["y"]) * A.local_update(cfg, clients, backend, k, w0),
                                  [len(clients[k]["train"]["y"])]]) for k in ids}
        rows, honest_ok = A.dropout_table(ids, a.victim, vec)
        out["A2_dropout_lie"] = {"rows": rows, "honest_dropout_recovery_correct": honest_ok}
        print("A2 done")
    # A3
    if want("A3"):
        out["A3_demographic_inference"] = A.demographic_inference(cfg, clients, backend, w0)
        print("A3 done")

    quiet = lambda *_: None
    honest = w_honest = None
    if want("A4") or want("A5") or want("A6"):
        t1 = time.time()
        honest, w_honest, _ = run_protocol(cfg, clients, backend, log=quiet)
        out["honest_run_seconds"] = time.time() - t1
        print("honest federated run done")
    if want("A4"):
        tz = COHORTS.index(a.inflate)
        a4 = {"honest": {"share_noise0": shares(honest, 0), f"share_noise{a.noise:g}": shares(honest, a.noise)}}
        for mode in ("in_range", "scale", "zero_others"):
            r, _, _ = run_protocol(cfg, clients, backend, log=quiet,
                                   institution_cls={a.liar: A.dishonest(tz, mode)})
            a4[mode] = {"share_noise0": shares(r, 0), f"share_noise{a.noise:g}": shares(r, a.noise),
                        "test_auroc": r["oracle_test"]["auroc"]}
            print(f"A4 {mode} done")
        out["A4_dishonest_institution"] = a4
    if want("A5"):
        pz = COHORTS.index(a.poison)
        pc = flip_labels(clients, pz, a.poison_frac, institutions=[a.poisoner])
        r, _, _ = run_protocol(cfg, pc, backend, log=quiet)
        out["A5_poisoning"] = {
            "honest_share": shares(honest, 0), "poisoned_share": shares(r, 0),
            "honest_test_auroc": {c: honest["oracle_test"]["cohorts"][c]["auroc"] for c in COHORTS},
            "poisoned_test_auroc": {c: r["oracle_test"]["cohorts"][c]["auroc"] for c in COHORTS},
            "honest_overall_auroc": honest["oracle_test"]["auroc"], "poisoned_overall_auroc": r["oracle_test"]["auroc"]}
        if a.a5_shapley_seeds:
            from cohort_fl.contribution import coalition_table, shapley_summary
            sh = {}
            for name, cl in (("honest", clients), ("poisoned", pc)):
                s = shapley_summary(coalition_table(cfg, cl, backend, a.a5_shapley_seeds, log=quiet), "loss")
                sh[name] = {"phi": s["phi"].tolist(), "share": s["share"].tolist(),
                            "share_ci": [x.tolist() for x in s["share_ci"]]}
                print(f"A5 Shapley {name} done")
            out["A5_poisoning"]["shapley"] = {"seeds": a.a5_shapley_seeds, **sh}
        print("A5 done")
    if want("A6"):
        out["A6_membership_inference"] = A.membership_inference(backend, w_honest, clients)
        print("A6 done")
    if want("A7"):
        C_u = a.update_clip or A.suggested_update_clip(cfg, clients, backend, w0)
        ts = {k: clients[k]["train"] for k in ids}
        rows = []
        for z in a.update_noise:
            c7 = replace(cfg, update_clip=C_u, update_noise=z)
            t1 = time.time()
            w = train_fedavg(c7, ts, backend, a.seed)
            ev = oracle_eval(backend, w, pooled(clients, "test"))
            a3 = A.demographic_inference(c7, clients, backend, w0, noisy=True)
            rows.append({"update_noise": z, "update_clip": C_u, "epsilon_institution_level": A.update_dp_epsilon(z, a.rounds),
                         "test_auroc": ev["auroc"], "cohort_test_auroc": {c: ev["cohorts"][c]["auroc"] for c in COHORTS},
                         "cohort_sensitivity": {c: ev["cohorts"][c]["sensitivity"] for c in COHORTS},
                         "A6": A.membership_inference(backend, w, clients),
                         "A3_mean_tvd_cohort_attack": float(np.mean([r["tvd_cohort_attack"] for r in a3])),
                         "A3_mean_tvd_cohort_guess": float(np.mean([r["tvd_cohort_guess_pooled"] for r in a3])),
                         "A3_mean_mi_rate_error": float(np.mean([abs(r["inferred_mi_rate"] - r["true_mi_rate"]) for r in a3])),
                         "A3_rows": a3, "seconds": time.time() - t1})
            print(f"A7 noise {z:g} done ({time.time() - t1:.0f}s)")
        a3_plain = A.demographic_inference(cfg, clients, backend, w0)
        out["A7_update_dp"] = {"rows": rows, "unprotected_A3_mean_tvd_cohort_attack":
                               float(np.mean([r["tvd_cohort_attack"] for r in a3_plain])),
                               "unprotected_A3_mean_mi_rate_error":
                               float(np.mean([abs(r["inferred_mi_rate"] - r["true_mi_rate"]) for r in a3_plain]))}
    if want("A8"):
        out["A8_dropouts"] = A.dropout_robustness(cfg, clients, backend, a.seed, a.dropout_rates, a.dropout_thresholds)
        print("A8 done")
    out["seconds"] = time.time() - t0

    od = os.path.join(a.results, "attacks", a.design, f"{a.backend}{'-synthetic' if a.synthetic else ''}_seed{a.seed}"
                      + ("_" + "".join(a.only) if a.only else "") + a.out_suffix)
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "attacks.json"), "w"), indent=1, default=float)
    md = report(out, a)
    open(os.path.join(od, "attacks.md"), "w").write(md)
    print(md)
    print(f"wrote {od}/attacks.json, attacks.md")


def report(o, a):
    L = [f"# Step 6 — attacks ({o['design']}, {o['backend']}{', synthetic data' if o['synthetic'] else ''}, seed {o['seed']})", "",
         f"Secure aggregation: double masking (Bonawitz et al. 2017) with dropout recovery and a consistency check, "
         f"threshold t = {o.get('threshold_t', '?')} of {o.get('n_institutions', '?')}. These tests give the server, or one "
         "institution, bad intentions.", ""]
    if "A1_collusion" in o:
        L += [f"## A1 Server colluding with institutions (victim: institution {a.victim})", "",
         "The FedAvg updates carry no DP noise, so whatever the colluders strip away is exposed exactly. "
         "The contribution measurements keep only the honest institutions' share of the noise.", "",
         "Isolation: the server also pretends honest institutions dropped, so the protocol returns a sum over "
         "only t survivors (double masking, default t).", "",
         "| Colluders | Honest left | Cosine(learned, victim update) | Victim exposed | Isolation: honest updates in sum | Isolation cosine | Isolation exposes victim | Noise multiplier left | ε (measurements) |",
         "|---|---|---|---|---|---|---|---|---|"]
        for r in o["A1_collusion"]:
            L.append(f"| {r['colluders']} | {r['honest_left']} | {r['cosine_with_victim_update']:.2f} | "
                 f"{'**yes**' if r['victim_exposed'] else 'no'} | {r['isolation_honest_in_sum']} | "
                 f"{r['isolation_cosine_with_victim_update']:.2f} | {'**yes**' if r['isolation_victim_exposed'] else 'no'} | "
                 f"{r['measurement_noise_multiplier']:.2f} | {r['epsilon_measurements']:.1f} |")
    if "A2_dropout_lie" in o:
        a2 = o["A2_dropout_lie"]
        L += ["", f"## A2 Server abuses dropout recovery (victim: institution {a.victim})", "",
              f"Honest dropout recovery reproduces the survivors' exact sum at every threshold: "
              f"{a2['honest_dropout_recovery_correct']}. Cell = what the server reads: **read** = the victim's update "
              "alone; a number = the smallest sum of honest updates it can force (isolation); · = nothing.", ""]
        rows = a2["rows"]
        cols = sorted({r["colluders"] for r in rows})
        for strat in ("dropout_lie", "split_view", "isolation"):
            L += [f"### {strat.replace('_', ' ')}", "",
                  "| Masking | t | " + " | ".join(f"c = {c}" for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
            for (m, t) in dict.fromkeys((r["masking"], r["threshold_t"]) for r in rows):
                cell = {r["colluders"]: r for r in rows if r["masking"] == m and r["threshold_t"] == t and r["strategy"] == strat}
                f = lambda r: "**read**" if r["victim_update_recovered"] else (str(r["honest_in_sum"]) if r["honest_in_sum"] else "·")
                L.append(f"| {m} | {t} | " + " | ".join(f(cell[c]) for c in cols) + " |")
            L.append("")
    if "A3_demographic_inference" in o:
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
    if "A5_poisoning" in o:
        p = o["A5_poisoning"]
        L += ["", f"## A5 Institution {a.poisoner} flips {100 * a.poison_frac:.0f}% of its {a.poison} labels", "",
              "| Cohort | Contribution share honest | poisoned | Test AUROC honest | poisoned |", "|---|---|---|---|---|"]
        for z, c in enumerate(COHORTS):
            L.append(f"| {c} | {pct(p['honest_share'][z])} | {pct(p['poisoned_share'][z])} | "
                     f"{p['honest_test_auroc'][c]:.3f} | {p['poisoned_test_auroc'][c]:.3f} |")
        L += ["", f"Overall test AUROC {p['honest_overall_auroc']:.3f} → {p['poisoned_overall_auroc']:.3f}. "
              "Contribution is reported per cohort, so the damage done by one institution shows up as a drop in "
              f"{a.poison}'s contribution: the demographic group is blamed for the institution's behaviour."]
        if "shapley" in p:
            q = p["shapley"]
            L += ["", f"Cohort Shapley contribution (validation loss, seeds {q['seeds']}):", "",
                  "| Cohort | Shapley share honest | 95% CI | poisoned | 95% CI |", "|---|---|---|---|---|"]
            for z, c in enumerate(COHORTS):
                L.append(f"| {c} | {pct(q['honest']['share'][z])} | [{pct(q['honest']['share_ci'][0][z])}, {pct(q['honest']['share_ci'][1][z])}] | "
                         f"{pct(q['poisoned']['share'][z])} | [{pct(q['poisoned']['share_ci'][0][z])}, {pct(q['poisoned']['share_ci'][1][z])}] |")
    if "A6_membership_inference" in o:
        m = o["A6_membership_inference"]
        L += ["", "## A6 Membership inference on the released global model", "",
              "Anyone holding the global model ranks ECGs by their loss: low loss → 'was in training'. Members = "
              "training records, non-members = test records. Attack AUROC 0.5 = coin flip; advantage = best TPR − FPR.", "",
              "| Group | Members | Non-members | Attack AUROC | Advantage |", "|---|---|---|---|---|"]
        for name, r in [("all", m["overall"])] + list(m["cohorts"].items()) + [("MI", m["MI"]), ("normal", m["normal"]),
                                                                             ("YF with MI", m["YF_MI"])]:
            L.append(f"| {name} | {r['n_members']} | {r['n_non_members']} | {r['attack_auroc']:.3f} | {pct(r['advantage'])} |")
    if "A7_update_dp" in o:
        a7 = o["A7_update_dp"]
        L += ["", "## A7 Mitigation: institution-level DP on the model updates", "",
              f"Each update clipped to L2 norm {a7['rows'][0]['update_clip']:.3g} and noised (distributed Gaussian, "
              "noise multiplier z); equal weights, so the record count is no longer sent. A3 attacks the victim's own "
              "noisy message (what a colluding server sees); A6 attacks the final model. "
              f"Without protection A3's mean cohort-mix TVD is {a7['unprotected_A3_mean_tvd_cohort_attack']:.2f} and "
              f"its mean MI-rate error {pct(a7['unprotected_A3_mean_mi_rate_error'])}.", "",
              "| z | ε (institution, δ=1e-5) | Test AUROC | YF AUROC | A3 mix TVD (attack / guess) | A3 MI-rate error | A6 AUROC | A6 YF AUROC | Train min |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in a7["rows"]:
            L.append(f"| {r['update_noise']:g} | {r['epsilon_institution_level']:.1f} | {r['test_auroc']:.3f} | "
                     f"{r['cohort_test_auroc']['YF']:.3f} | {r['A3_mean_tvd_cohort_attack']:.2f} / {r['A3_mean_tvd_cohort_guess']:.2f} | "
                     f"{pct(r['A3_mean_mi_rate_error'])} | {r['A6']['overall']['attack_auroc']:.3f} | "
                     f"{r['A6']['cohorts']['YF']['attack_auroc']:.3f} | {r['seconds'] / 60:.1f} |")
    if "A8_dropouts" in o:
        L += ["", "## A8 Honest dropouts under double masking", "",
              "Each institution misses each FedAvg round with probability p, after sharing its keys. A round with "
              "fewer than t survivors aborts and the global model is left unchanged.", "",
              "| t | p | Test AUROC | YF AUROC | Rounds aborted | Mean survivors | Secure-aggregation s/round | Wall s/round | kB sent per institution per round |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in o["A8_dropouts"]:
            L.append(f"| {r['threshold_t']} | {r['dropout']:g} | {r['test_auroc']:.3f} | {r['cohort_test_auroc']['YF']:.3f} | "
                     f"{r['rounds_aborted']}/{r['rounds']} | {r['mean_survivors']:.2f} | {r['secagg_seconds_per_round']:.2f} | "
                     f"{r['wall_seconds_per_round']:.2f} | {r['bytes_per_institution_per_round'] / 1000:.0f} |")
    L += ["", f"Run time {o['seconds'] / 60:.1f} min."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
