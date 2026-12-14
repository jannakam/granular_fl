"""
One cohort end to end (default: younger women), from finished runs. No training.

    python report_walkthrough.py --design demo_balanced --backend torch
    python report_walkthrough.py --design demo_severe --backend numpy --synthetic

Pulls together, for one cohort:
  1. its data: records and MI cases at each institution, data share
  2. how well the full federated model serves it (test AUROC, sensitivity, specificity)
  3. what changes when its data is left out (for it, and for every other cohort)
  4. its contribution: Shapley share, pull, leave-one-out, group-order range,
     who it teaches (cross-contribution row) and who teaches it (column)
  5. the size control: its share when every cohort has the same number of MI and normal records
  6. privacy: membership inference against it, and what DP on the updates costs it

Needs  results/contribution/<design>__mi-natural/<tail>/contribution.json        (exp_contribution.py)
       results/contribution/<design>__mi-matched/<tail>/contribution.json        (… --cohort-mi matched)
       results/attacks/<design>/<tail>_seed0_A6A7/attacks.json                    (step6_attacks.py --only A6 A7)
Missing pieces are skipped. Output  results/walkthrough/<design>/<tail>/walkthrough_<cohort>.md
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl.cli import DESIGNS, add_data_source, load_clients, make_backend
from cohort_fl.cohorts import COHORTS


def pct(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", default="random_one_skewed", choices=DESIGNS)
    ap.add_argument("--backend", default="torch", choices=["torch", "numpy"])
    ap.add_argument("--cohort", default="YF", choices=COHORTS)
    ap.add_argument("--attacks-design", default="random_one_skewed", choices=DESIGNS, help="design of the A6/A7 run")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default=None)
    add_data_source(ap)
    a = ap.parse_args()
    tail = a.backend + ("-synthetic" if a.synthetic else "")
    z = COHORTS.index(a.cohort)
    c = a.cohort

    nat = load(os.path.join(a.results, "contribution", f"{a.design}__mi-natural", tail, "contribution.json"))
    mat = load(os.path.join(a.results, "contribution", f"{a.design}__mi-matched", tail, "contribution.json"))
    att = load(os.path.join(a.results, "attacks", a.attacks_design, f"{tail}_seed0_A6A7", "attacks.json"))

    L = [f"# {c} end to end — {a.design} ({tail})", ""]

    # 1. data
    clients = load_clients(a, make_backend(a)) if (a.synthetic or os.path.exists(a.data)) else None
    if clients:
        L += ["## 1. Data", "", "| Institution | Training records | of which " + c + " | " + c + " MI cases | " + c + " share of institution |",
              "|---|---|---|---|---|"]
        tot_c = tot = mi = 0
        for k in sorted(clients):
            tr = clients[k]["train"]
            n, m = len(tr["y"]), tr["cohort"] == z
            tot, tot_c, mi = tot + n, tot_c + int(m.sum()), mi + int(tr["y"][m].sum())
            L.append(f"| {k} | {n} | {int(m.sum())} | {int(tr['y'][m].sum())} | {pct(m.sum() / max(n, 1))} |")
        L += ["", f"Federation: {tot_c} of {tot} training records ({pct(tot_c / tot)}), {mi} with MI "
              f"({pct(mi / max(tot_c, 1))} MI rate).", ""]

    if nat:
        P = nat["performance"]
        full, wo = P["all"], P.get(f"without_{c}")
        L += ["## 2. How the full model serves this cohort (test set, seed average)", "",
              f"AUROC {full['cohorts'][c]['auroc']:.3f}, sensitivity {pct(full['cohorts'][c]['sensitivity'])}, "
              f"specificity {pct(full['cohorts'][c]['specificity'])}, on {full['cohorts'][c]['n']} test patients "
              f"({full['cohorts'][c]['n_MI']} with MI). Overall AUROC {full['auroc']:.3f}.", ""]
        if wo:
            L += [f"## 3. Leave {c}'s training data out", "",
                  "| Test cohort | AUROC with / without | Sensitivity with / without | Specificity with / without |",
                  "|---|---|---|---|"]
            for d in COHORTS:
                f, w = full["cohorts"][d], wo["cohorts"][d]
                L.append(f"| {d} | {f['auroc']:.3f} / {w['auroc']:.3f} | {pct(f['sensitivity'])} / {pct(w['sensitivity'])} | "
                         f"{pct(f['specificity'])} / {pct(w['specificity'])} |")
            L += ["", f"Overall AUROC {full['auroc']:.3f} → {wo['auroc']:.3f}.", ""]
        U, lo, o = nat["utilities"], nat["leave_one_out"], nat["order"]
        M = np.array(nat["cross_matrix"])
        L += ["## 4. Contribution", "",
              f"| Measure | {c} |", "|---|---|",
              f"| Data share | {pct(nat['data_share'][z])} |",
              f"| Shapley share, validation loss (confidence) | **{pct(U['loss']['share'][z])}** "
              f"[{pct(U['loss']['share_ci'][0][z])}, {pct(U['loss']['share_ci'][1][z])}] |",
              f"| Pull (share ÷ data share) | {U['loss']['pull'][z]:.2f} |",
              f"| Shapley share, AUROC (ranking) | {pct(U['auroc']['share'][z])} |",
              f"| Shapley share, cohort-balanced loss | {pct(U['loss_bal']['share'][z])} |",
              f"| Leave-one-out share | {pct(lo['loss']['share'][z])} |",
              f"| Credited one group at a time, lowest – highest of 24 orders | {pct(o['single_order_share_min'][z])} – {pct(o['single_order_share_max'][z])} |",
              "", f"What {c}'s data does for each cohort's validation loss (row) and what each cohort's data does for {c} (column):", "",
              "| Cohort d | " + c + " → d | d → " + c + " |", "|---|---|---|"]
        for d, dn in enumerate(COHORTS):
            L.append(f"| {dn} | {M[z, d]:.4f} | {M[d, z]:.4f} |")
        L.append("")
    if mat:
        U = mat["utilities"]["loss"]
        L += ["## 5. Size control (every cohort cut to the same MI and normal counts)", "",
              f"Training records: {mat['training_records']}.", "",
              "| Cohort | Shapley share | 95% CI | Pull (vs 25%) |", "|---|---|---|---|"]
        for d, dn in enumerate(COHORTS):
            L.append(f"| {dn} | {pct(U['share'][d])} | [{pct(U['share_ci'][0][d])}, {pct(U['share_ci'][1][d])}] | {U['pull'][d]:.2f} |")
        L += ["", f"If {c}'s share comes back to about 25% here, its low natural share was about how many MI "
              "cases it has; if it stays low, it is about who the patients are.", ""]
    if att:
        L += [f"## 6. Privacy ({a.attacks_design} design)", ""]
        m = att.get("A6_membership_inference")
        if m:
            L += [f"Membership inference on the global model: attack AUROC {m['cohorts'][c]['attack_auroc']:.3f} for {c} "
                  f"(all patients {m['overall']['attack_auroc']:.3f}; {c} with MI {m['YF_MI']['attack_auroc']:.3f} "
                  f"on {m['YF_MI']['n_non_members']} held-out cases). 0.5 = coin flip.", ""]
        a7 = att.get("A7_update_dp")
        if a7:
            L += ["| DP noise on updates z | ε | " + c + " test AUROC | " + c + " sensitivity | Attack AUROC on " + c + " |",
                  "|---|---|---|---|---|"]
            for r in a7["rows"]:
                L.append(f"| {r['update_noise']:g} | {r['epsilon_institution_level']:.1f} | {r['cohort_test_auroc'][c]:.3f} | "
                         f"{pct(r['cohort_sensitivity'][c])} | {r['A6']['cohorts'][c]['attack_auroc']:.3f} |")
            L.append("")
    od = os.path.join(a.results, "walkthrough", a.design, tail)
    os.makedirs(od, exist_ok=True)
    open(os.path.join(od, f"walkthrough_{c}.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"wrote {od}/walkthrough_{c}.md")


if __name__ == "__main__":
    main()
