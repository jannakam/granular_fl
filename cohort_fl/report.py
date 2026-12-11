"""Readable Markdown reports."""
import numpy as np
from .cohorts import COHORTS, COHORT_NAMES


def _p(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


def _f(x, d=2):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def federated(res):
    c, main = res["config"], res["levels"][f"{float(res['main_noise']):g}"]
    s2, s4, perf = main["step2"], main["step4"], main["released_performance"]
    ot = res["oracle_test"]
    L = [f"# Federated run — {c['design']} ({c['backend']}, seed {c['seed']})", "",
         f"{c['rounds']} FedAvg rounds, {c['local_epochs']} local epoch(s) per round, lr {c['lr']}, "
         f"batch {c['batch_size']}. Contribution measured every {c['measure_every']} round(s).", "",
         f"**Privacy (Step 5):** noise multiplier {c['noise']}, ε = {_f(main['epsilon'])} at δ = {c['delta']} "
         f"(record-level, {main['n_releases']} noisy releases); per-record clip {c['clip']}; "
         f"minimum cohort size {c['min_institutions']} institutions × {c['min_records']} records.", ""]
    if res["suppressed"]:
        L += [f"Withheld by the minimum cohort size: {', '.join(res['suppressed'])}.", ""]
    L += ["## Step 2 — Demographic and label skew (released totals)", "",
          f"Mean TVD between each institution and the pooled distribution: joint **{s2['tvd_joint']:.3f}**, "
          f"demographic {s2['tvd_demographic']:.3f}, diagnosis {s2['tvd_diagnosis']:.3f} (0 = identical, 1 = disjoint).", "",
          "## Steps 2 & 4 — Data share vs contribution", "",
          "| Cohort | Training records (normal / MI) | Data share | MI rate | Contribution share | Pull | Gap | "
          "Sensitivity | Specificity |", "|---|---|---|---|---|---|---|---|---|"]
    for z, cn in enumerate(COHORTS):
        if cn not in res["released"]:
            continue
        n0, n1 = s2["counts"][z]
        L.append(f"| {COHORT_NAMES[cn]} | {n0:.0f} / {n1:.0f} | {_p(s2['data_share'][z])} | {_p(s2['mi_rate'][z])} | "
                 f"{_p(s4['contribution_share'][z])} | {_f(s4['pull'][z])} | {100 * s4['gap'][z]:+.1f} pts | "
                 f"{_p(perf[cn]['sensitivity'])} | {_p(perf[cn]['specificity'])} |")
    L += ["", "Pull = contribution share ÷ data share (above 1: the cohort shaped the model more than its "
          "record count suggests). Counts, sensitivity and specificity are the noisy released totals.", "",
          "## Step 3 — Global model (simulation-only check)", "",
          f"Test AUROC on all institutions' test records: **{_f(ot['auroc'], 3)}**", "",
          "| Cohort | Test records (MI) | AUROC | Sensitivity | Specificity |", "|---|---|---|---|---|"]
    for cn in COHORTS:
        e = ot["cohorts"][cn]
        L.append(f"| {COHORT_NAMES[cn]} | {e['n']} ({e['n_MI']}) | {_f(e['auroc'], 3)} | "
                 f"{_p(e['sensitivity'])} | {_p(e['specificity'])} |")
    if len(res["levels"]) > 1:
        L += ["", "## Noise sweep (same training run, measurements released at each level)", "",
              "| Noise multiplier | ε | " + " | ".join(f"{c} share" for c in res["released"]) + " |",
              "|---|---|" + "---|" * len(res["released"])]
        for k, lv in res["levels"].items():
            L.append(f"| {lv['noise']:g} | {_f(lv['epsilon'])} | " + " | ".join(
                _p(lv["step4"]["contribution_share"][COHORTS.index(c)]) for c in res["released"]) + " |")
    return "\n".join(L) + "\n"


def validation(fed, cmp, values, oracle):
    rel = fed["released"]
    main = fed["levels"][f"{float(fed['main_noise']):g}"]
    L = [f"# Step 7 — Validation against reference Shapley values — {fed['config']['design']} "
         f"({fed['config']['backend']}, seed {fed['config']['seed']})", "",
         "Reference: exact Shapley values from retraining on all 16 cohort combinations; "
         "value = reduction in validation loss.", "",
         "| Cohort | Data share | Estimated contribution share | Reference Shapley share | Reference (AUROC value) | "
         "Estimated pull | Reference pull | Sensitivity | Specificity | AUROC |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for cn in rel:
        z = COHORTS.index(cn)
        ds, es = main["step2"]["data_share"][z], main["step4"]["contribution_share"][z]
        rs = cmp["shapley_share"][cn]
        e = oracle["cohorts"][cn]
        L.append(f"| {COHORT_NAMES[cn]} | {_p(ds)} | {_p(es)} | {_p(rs)} | {_p(cmp['shapley_auroc_share'][cn])} | "
                 f"{_f(es / ds)} | {_f(rs / ds)} | {_p(e['sensitivity'])} | {_p(e['specificity'])} | {_f(e['auroc'], 3)} |")
    L += ["", "## Accuracy of the estimate at each privacy level", "",
          "| Noise multiplier | ε | Same ranking as reference | Kendall τ | Mean share error | "
          "Data share alone: same ranking | τ | Mean share error |", "|---|---|---|---|---|---|---|---|"]
    for k, lv in cmp["levels"].items():
        e, d = lv["estimate_vs_shapley"], lv["data_share_vs_shapley"]
        L.append(f"| {lv['noise']:g} | {_f(lv['epsilon'])} | {e['same_order']} | {_f(e['kendall_tau'])} | "
                 f"{100 * e['mean_abs_error']:.1f} pts | {d['same_order']} | {_f(d['kendall_tau'])} | "
                 f"{100 * d['mean_abs_error']:.1f} pts |")
    L += ["", "## Coalitions", "", "| Coalition | Validation loss | Validation AUROC |", "|---|---|---|"]
    for S, v in values.items():
        L.append(f"| {'+'.join(COHORTS[z] for z in S) or '(none)'} | {v['val_loss']:.4f} | {_f(v['val_auroc'], 3)} |")
    return "\n".join(L) + "\n"
