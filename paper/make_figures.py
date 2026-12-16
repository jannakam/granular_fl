"""
Figures for the paper, from the latest CNN results.

    python paper/make_figures.py [path/to/attacks.json]

Inputs   paper/data/*.md        CNN results of the random_one_skewed design (copied from results/)
         attacks.json           Step 6 run under double masking (results/attacks/.../torch_seed0_double)
Outputs  paper/figures/*.pdf
"""
import json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, OUT = os.path.join(HERE, "data"), os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
COH = ["YM", "OM", "YF", "OF"]
NAMES = {"YM": "Younger men", "OM": "Older men", "YF": "Younger women", "OF": "Older women"}
# validated categorical slots (dataviz reference palette, light): blue, orange, aqua, yellow
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, INK, INK2, GRID = "#b4b4b4", "#191919", "#666666", "#e7e7e7"
CRIT = "#dc3c3d"
COL1, COL2 = 3.5, 7.16                                   # IEEE column / page width (in)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 1.5,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


# ------------------------------------------------------------------ md table parsing
def tables(path):
    """Every markdown table in a file, keyed by the heading above it: {heading: [rows as lists]}."""
    out, head, cur = {}, None, None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("#"):
            head = line.lstrip("#").strip()
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(re.fullmatch(r"-+", c) for c in cells):
                continue
            if cur is None:
                cur = []
                out.setdefault(head, []).append(cur)
            cur.append(cells)
        else:
            cur = None
    return out


def num(s):
    s = s.replace("*", "").replace("%", "").replace(",", "").replace("−", "-").strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


def ci(s):
    a, b = re.findall(r"-?[\d.]+", s)[:2]
    return float(a), float(b)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)
    print("wrote", name)


def bar_ends(ax):
    ax.axhline(0, color=INK2, lw=0.6, zorder=1)


# ------------------------------------------------------------------ data and contribution figures
def fig_hospitals():
    t = tables(os.path.join(DATA, "hospitals.md"))["Training records only"][0]
    rows = [r for r in t[1:] if r[0] != "all"]
    hosp = [r[0] for r in rows]
    ecg = np.array([[num(r[3 + 2 * j]) for j in range(4)] for r in rows])
    mi = np.array([[num(r[4 + 2 * j]) for j in range(4)] for r in rows])
    fig, ax = plt.subplots(figsize=(COL1, 1.75))
    left = np.zeros(len(rows))
    y = np.arange(len(rows))[::-1]
    for j, (c, col) in enumerate(zip(COH, (S1, S2, S3, S4))):
        ax.barh(y, ecg[:, j], left=left, color=col, edgecolor="white", linewidth=1.0, height=0.68, label=NAMES[c])
        left += ecg[:, j]
    for yi, r, tot, m in zip(y, rows, left, mi.sum(1)):
        ax.text(tot + 25, yi, f"{100 * m / tot:.0f}% MI", va="center", fontsize=6.5, color=INK2)
    ax.set_yticks(y, [f"H{h}" + (" (women only)" if h == "1" else "") for h in hosp])
    ax.set_xlabel("Training ECGs")
    ax.set_xlim(0, 2000)
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.45, 1.0), handlelength=1, columnspacing=0.8)
    save(fig, "fig_hospitals")


def contribution_tables(name):
    return tables(os.path.join(DATA, name))


def fig_contribution():
    T = contribution_tables("contribution_federation.md")
    main = T["Contribution (validation loss, pooled)"][0][1:]
    util = T["Other utilities"][0][1:]
    share = np.array([num(r[1]) for r in main])
    shap = np.array([num(r[3]) for r in main])
    lo, hi = np.array([ci(r[4]) for r in main]).T
    auroc = np.array([num(r[3]) for r in util])
    x = np.arange(4)
    w = 0.26
    fig, ax = plt.subplots(figsize=(COL1, 1.9))
    ax.bar(x - w, share, w * 0.92, color=GRAY, label="Data share (null)")
    ax.bar(x, shap, w * 0.92, color=S1, label="Shapley share, val. loss")
    ax.errorbar(x, shap, yerr=[shap - lo, hi - shap], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    ax.bar(x + w, auroc, w * 0.92, color=S2, label="Shapley share, AUROC")
    bar_ends(ax)
    ax.set_xticks(x, [NAMES[c] for c in COH])
    ax.set_ylabel("Share of total value (%)")
    ax.set_ylim(-12, 48)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1, columnspacing=0.6)
    save(fig, "fig_contribution")


def fig_cross():
    T = contribution_tables("contribution_federation.md")
    M = np.array([[num(v) for v in r[1:]] for r in T["Cross-contribution (Shapley value on each cohort's validation loss)"][0][1:]])
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    v = np.abs(M).max()
    fig, ax = plt.subplots(figsize=(COL1 * 0.78, 1.85))
    ax.imshow(M, cmap=cmap, vmin=-v, vmax=v)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(4), COH)
    ax.set_yticks(range(4), COH)
    ax.set_xlabel("Validation loss of cohort (beneficiary)")
    ax.set_ylabel("Training data of cohort")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    save(fig, "fig_cross")


def fig_order():
    T = contribution_tables("contribution_federation.md")
    o = T["Training order"][0][1:]
    pos = T["Training order"][1][1:]
    shap = np.array([num(r[1]) for r in o])
    mn, mx = np.array([num(r[2]) for r in o]), np.array([num(r[3]) for r in o])
    first, last = np.array([num(r[1]) for r in pos]), np.array([num(r[2]) for r in pos])
    sd_seed = np.array([num(r[5]) for r in o])
    y = np.arange(4)[::-1]
    fig, ax = plt.subplots(figsize=(COL1, 1.7))
    for yi, a, b in zip(y, mn, mx):
        ax.plot([a, b], [yi, yi], color=GRAY, lw=5, solid_capstyle="round", zorder=2)
    ax.scatter(first, y, s=22, color=S2, zorder=3, label="Added first (mean of 6 orders)")
    ax.scatter(last, y, s=22, color=S3, zorder=3, marker="s", label="Added last")
    ax.errorbar(shap, y, xerr=1.96 * sd_seed / np.sqrt(5), fmt="D", ms=4.5, color=S1, ecolor=S1, elinewidth=1,
                zorder=4, label="Shapley (order-averaged)")
    ax.set_yticks(y, [NAMES[c] for c in COH])
    ax.set_xlabel("Credited share (%); grey bar = range over all 24 cohort orders")
    ax.axvline(0, color=INK2, lw=0.6)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=3, handletextpad=0.2, columnspacing=0.6)
    save(fig, "fig_order")


def fig_loo():
    T = contribution_tables("contribution_federation.md")
    r = T["Leave-one-out vs Shapley (same retrained models)"][0][1:]
    sh, loo = np.array([num(v[1]) for v in r]), np.array([num(v[2]) for v in r])
    sd = np.array([num(v[3]) for v in r])
    x, w = np.arange(4), 0.36
    fig, ax = plt.subplots(figsize=(COL1, 1.7))
    ax.bar(x - w / 2, sh, w * 0.92, color=S1, label="Shapley")
    ax.bar(x + w / 2, loo, w * 0.92, color=S2, label="Leave-one-out")
    ax.errorbar(x + w / 2, loo, yerr=1.96 * sd / np.sqrt(5), fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    bar_ends(ax)
    ax.set_xticks(x, [NAMES[c] for c in COH])
    ax.set_ylabel("Share, val. loss (%)")
    ax.legend(ncol=2, loc="upper left")
    save(fig, "fig_loo")


def fig_institution_order():
    t = tables(os.path.join(DATA, "institution_order.md"))
    last = t["sequential"][1][1:]
    H = [r[0] for r in last]
    A = np.array([[num(v) for v in r[1:]] for r in last])
    fig, ax = plt.subplots(figsize=(COL1, 1.6))
    for j, (c, col, mk) in enumerate(zip(COH, (S1, S2, S3, S4), "o^sD")):
        ax.plot(range(len(H)), A[:, j], color=col, marker=mk, ms=4, lw=1.2, label=NAMES[c])
    ax.set_xticks(range(len(H)), [f"H{h}" for h in H])
    ax.set_xlabel("Hospital that trains last in each sequential round")
    ax.set_ylabel("Test AUROC")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=0.6)
    save(fig, "fig_institution_order")


# ------------------------------------------------------------------ attack figures (double masking run)
def fig_a2(a2):
    rows = a2["rows"]
    strategies = [("dropout_lie", "Dropout lie"), ("split_view", "Split view"), ("isolation", "Isolation")]
    maskings = [("pairwise only", "Pairwise masking"), ("double", "Double masking")]
    ts = sorted({r["threshold_t"] for r in rows})
    cs = sorted({r["colluders"] for r in rows})
    seq = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be"]
    fig, axes = plt.subplots(2, 3, figsize=(COL2 * 0.82, 2.9), sharex=True, sharey=True)
    for i, (mk, ml) in enumerate(maskings):
        for j, (sk, sl) in enumerate(strategies):
            ax = axes[i, j]
            ax.grid(False)
            for a, t in enumerate(ts):
                for b, c in enumerate(cs):
                    r = next(r for r in rows if r["masking"] == mk and r["strategy"] == sk
                             and r["threshold_t"] == t and r["colluders"] == c)
                    if r["victim_update_recovered"]:
                        col, txt, tc = CRIT, "read", "white"
                    elif r["honest_in_sum"]:
                        k = r["honest_in_sum"]
                        col, txt, tc = seq[min(k - 2, 4)], f"Σ{k}", "white" if k >= 4 else INK
                    else:
                        col, txt, tc = "#efefef", "–", INK2
                    ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, facecolor=col, edgecolor="white", lw=1.5))
                    ax.text(b, a, txt, ha="center", va="center", fontsize=6.5, color=tc)
            ax.set_xlim(-0.5, len(cs) - 0.5)
            ax.set_ylim(-0.5, len(ts) - 0.5)
            ax.set_xticks(range(len(cs)), cs)
            ax.set_yticks(range(len(ts)), ts)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(sl, fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{ml}\nthreshold $t$")
            if i == 1:
                ax.set_xlabel("colluding institutions $c$")
    save(fig, "fig_a2_matrix")


def fig_a1(a1):
    c = [r["colluders"] for r in a1]
    fig, ax = plt.subplots(figsize=(COL1, 1.7))
    ax.plot(c, [r["cosine_with_victim_update"] for r in a1], color=S1, marker="o", ms=4,
            label="Aggregate of all honest updates")
    ax.plot(c, [r["isolation_cosine_with_victim_update"] for r in a1], color=S2, marker="s", ms=4,
            label="Isolation: sum of $t-c$ honest updates")
    for r in a1:
        if r["isolation_victim_exposed"] and not r["victim_exposed"]:
            ax.annotate("victim\nexposed", (r["colluders"], 1.0), xytext=(r["colluders"] - 1.3, 0.93),
                        fontsize=6.5, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xlabel("Colluding institutions $c$")
    ax.set_ylabel("Cosine with victim update")
    ax.set_xticks(c)
    ax.legend(loc="upper left")
    save(fig, "fig_a1_collusion")


def fig_a8(a8):
    ts = sorted({r["threshold_t"] for r in a8})
    ps = sorted({r["dropout"] for r in a8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL1, 1.55))
    w = 0.38
    for k, (t, col) in enumerate(zip(ts, (S1, S2))):
        rr = [next(r for r in a8 if r["threshold_t"] == t and r["dropout"] == p) for p in ps]
        x = np.arange(len(ps)) + (k - 0.5) * w
        ax1.bar(x, [100 * r["rounds_aborted"] / r["rounds"] for r in rr], w * 0.92, color=col, label=f"$t={t}$")
        ax2.plot(range(len(ps)), [r["test_auroc"] for r in rr], color=col, marker="o", ms=4, label=f"$t={t}$")
    for ax in (ax1, ax2):
        ax.set_xticks(range(len(ps)), [f"{p:g}" for p in ps])
        ax.set_xlabel("Dropout probability $p$")
    ax1.set_ylabel("Rounds aborted (%)")
    ax2.set_ylabel("Test AUROC")
    ax1.legend(loc="upper left")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_a8_dropout")


def fig_a7(a7):
    rows = a7["rows"]
    z = [r["update_noise"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL1, 1.6))
    ax1.plot(z, [r["test_auroc"] for r in rows], color=S1, marker="o", ms=4, label="All")
    ax1.plot(z, [r["cohort_test_auroc"]["YF"] for r in rows], color=S3, marker="s", ms=4, label="Younger women")
    ax1.set_ylabel("Test AUROC")
    ax1.legend(loc="lower left")
    ax2.plot(z, [r["A3_mean_tvd_cohort_attack"] for r in rows], color=S2, marker="o", ms=4, label="Attack (A3)")
    ax2.axhline(rows[0]["A3_mean_tvd_cohort_guess"], color=INK2, lw=1, ls="--", label="Guess pooled mix")
    ax2.set_ylabel("Cohort-mix error (TVD)")
    ax2.legend(loc="lower right")
    for ax in (ax1, ax2):
        ax.set_xlabel("Update noise multiplier $z$")
        ax.set_xticks(z, [f"{v:g}" for v in z])
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_a7_dp")


def fig_a6(a6):
    groups = [("All", a6["overall"])] + [(NAMES[c], a6["cohorts"][c]) for c in COH] + \
             [("MI", a6["MI"]), ("Normal", a6["normal"]), ("YF with MI", a6["YF_MI"])]
    y = np.arange(len(groups))[::-1]
    fig, ax = plt.subplots(figsize=(COL1, 1.8))
    v = [g[1]["attack_auroc"] for g in groups]
    ax.barh(y, [x - 0.5 for x in v], left=0.5, height=0.62, color=[S1] + [S2] * 4 + [S3] * 2 + [CRIT])
    for yi, (n, g) in zip(y, groups):
        ax.text(max(g["attack_auroc"], 0.5) + 0.002, yi, f"{g['attack_auroc']:.3f}  (n={g['n_members']}/{g['n_non_members']})",
                va="center", fontsize=6, color=INK2)
    ax.axvline(0.5, color=INK2, lw=0.8)
    ax.set_yticks(y, [g[0] for g in groups])
    ax.set_xlim(0.49, 0.62)
    ax.set_xlabel("Membership-inference AUROC (0.5 = chance)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_a6_membership")


def fig_a4(a4, a5):
    modes = [("honest", "Honest"), ("in_range", "In-range lie"), ("scale", "Scale ×5"), ("zero_others", "Zero others")]
    x, w = np.arange(4), 0.2
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(COL2, 1.75), gridspec_kw={"width_ratios": [1.25, 1]})
    for k, (m, lab) in enumerate(modes):
        sh = 100 * np.array(a4[m]["share_noise0"])
        ax.bar(x + (k - 1.5) * w, sh, w * 0.92, color=[GRAY, S1, S2, S3][k], label=lab)
    ax.set_xticks(x, [NAMES[c] for c in COH])
    ax.set_ylabel("Gradient-alignment share (%)")
    ax.set_title("(a) A4: one hospital misreports younger women's contribution", fontsize=8)
    ax.legend(ncol=4, loc="upper left", fontsize=6.5, handlelength=1, columnspacing=0.6)
    hs, ps = 100 * np.array(a5["honest_share"]), 100 * np.array(a5["poisoned_share"])
    bx.bar(x - 0.18, hs, 0.34, color=GRAY, label="Honest")
    bx.bar(x + 0.18, ps, 0.34, color=CRIT, label="Hospital poisons OM labels")
    bx.set_xticks(x, [NAMES[c] for c in COH])
    bx.set_title("(b) A5: label flipping at one hospital", fontsize=8)
    bx.legend(loc="upper left", fontsize=6.5)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_a4_a5")


def main():
    fig_hospitals(); fig_contribution(); fig_cross(); fig_order(); fig_loo(); fig_institution_order()
    if len(sys.argv) > 1:
        o = json.load(open(sys.argv[1]))
        if "A2_dropout_lie" in o: fig_a2(o["A2_dropout_lie"])
        if "A1_collusion" in o: fig_a1(o["A1_collusion"])
        if "A8_dropouts" in o: fig_a8(o["A8_dropouts"])
        if "A7_update_dp" in o: fig_a7(o["A7_update_dp"])
        if "A6_membership_inference" in o: fig_a6(o["A6_membership_inference"])
        if "A4_dishonest_institution" in o and "A5_poisoning" in o:
            fig_a4(o["A4_dishonest_institution"], o["A5_poisoning"])
        write_tex(o)



# ------------------------------------------------------------------ numbers and tables for the text
def write_tex(o):
    """paper/figures/results.tex: \\newcommand per number quoted in the text, and LaTeX tables."""
    M = {}
    f2, f3 = (lambda v: f"{v:.2f}"), (lambda v: f"{v:.3f}")
    pc = lambda v: f"{100 * v:.1f}\\%"
    M["AttackBackend"] = {"torch": "CNN", "numpy": "logistic"}[o["backend"]]
    M["ThreshDefault"] = str(o.get("threshold_t", 5))
    a1 = o["A1_collusion"]
    M["AoneCosZero"], M["AoneCosFour"] = f2(a1[0]["cosine_with_victim_update"]), f2(a1[4]["cosine_with_victim_update"])
    M["AoneIsoCosZero"], M["AoneIsoCosThree"] = f2(a1[0]["isolation_cosine_with_victim_update"]), f2(a1[3]["isolation_cosine_with_victim_update"])
    M["AoneEpsZero"], M["AoneEpsFour"] = f"{a1[0]['epsilon_measurements']:.1f}", f"{a1[4]['epsilon_measurements']:.1f}"
    a3 = o["A3_demographic_inference"]
    M["AthreeTvdAtt"] = f2(np.mean([r["tvd_cohort_attack"] for r in a3]))
    M["AthreeTvdGuess"] = f2(np.mean([r["tvd_cohort_guess_pooled"] for r in a3]))
    M["AthreeMiErr"] = pc(np.mean([abs(r["inferred_mi_rate"] - r["true_mi_rate"]) for r in a3]))
    M["AthreeMiErrGuess"] = pc(np.mean([abs(np.mean([q["true_mi_rate"] for q in a3]) - r["true_mi_rate"]) for r in a3]))
    a4 = o["A4_dishonest_institution"]
    yf = COH.index("YF")
    M["AfourHonest"], M["AfourInRange"] = pc(a4["honest"]["share_noise0"][yf]), pc(a4["in_range"]["share_noise0"][yf])
    M["AfourScale"], M["AfourZero"] = pc(a4["scale"]["share_noise0"][yf]), pc(a4["zero_others"]["share_noise0"][yf])
    a5 = o["A5_poisoning"]
    om = COH.index("OM")
    M["AfiveOMHonest"], M["AfiveOMPoison"] = pc(a5["honest_share"][om]), pc(a5["poisoned_share"][om])
    M["AfiveAucHonest"], M["AfiveAucPoison"] = f3(a5["honest_overall_auroc"]), f3(a5["poisoned_overall_auroc"])
    a6 = o["A6_membership_inference"]
    M["AsixAll"], M["AsixYFMI"] = f3(a6["overall"]["attack_auroc"]), f3(a6["YF_MI"]["attack_auroc"])
    M["AsixAdvAll"], M["AsixAdvYFMI"] = pc(a6["overall"]["advantage"]), pc(a6["YF_MI"]["advantage"])
    M["AsixMI"], M["AsixNormal"] = f3(a6["MI"]["attack_auroc"]), f3(a6["normal"]["attack_auroc"])
    a7 = o["A7_update_dp"]["rows"]
    for r, k in zip(a7, ["Zero", "Half", "One", "Two"]):
        M[f"Aseven{k}Auc"], M[f"Aseven{k}YF"] = f3(r["test_auroc"]), f3(r["cohort_test_auroc"]["YF"])
        M[f"Aseven{k}Tvd"] = f2(r["A3_mean_tvd_cohort_attack"])
    M["AsevenClip"] = f"{a7[0]['update_clip']:.3g}"
    a8 = o["A8_dropouts"]
    g = lambda t, p: next(r for r in a8 if r["threshold_t"] == t and abs(r["dropout"] - p) < 1e-9)
    for t, tn in ((4, "Four"), (5, "Five")):
        for p, pn in ((0.1, "One"), (0.2, "Two"), (0.3, "Three")):
            M[f"Aeight{tn}{pn}Ab"] = str(g(t, p)["rounds_aborted"])
            M[f"Aeight{tn}{pn}Auc"] = f3(g(t, p)["test_auroc"])
    M["AeightAucZero"] = f3(g(5, 0.0)["test_auroc"])
    M["AeightSecPerRound"] = f2(np.mean([r["secagg_seconds_per_round"] for r in a8]))
    M["AeightWallPerRound"] = f"{np.mean([r['wall_seconds_per_round'] for r in a8]):.1f}"
    M["AeightKB"] = f"{a8[0]['bytes_per_institution_per_round'] / 1000:.0f}"
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
    # A3 table
    T = ["\\begin{tabular}{@{}c r c c c c c@{}}", "\\toprule",
         "Hosp. & $n_k$ & True mix (\\%) & Inferred (\\%) & TVD & TVD$_0$ & MI rate true / inf. \\\\", "\\midrule"]
    for r in a3:
        mix = lambda v: "/".join(f"{100 * x:.0f}" for x in v)
        T.append(f"H{r['institution']} & {r['records_in_clear']:,} & {mix(r['true_cohort_mix'])} & {mix(r['inferred_cohort_mix'])} & "
                 f"{r['tvd_cohort_attack']:.2f} & {r['tvd_cohort_guess_pooled']:.2f} & "
                 f"{100 * r['true_mi_rate']:.1f} / {100 * r['inferred_mi_rate']:.1f} \\\\")
    T += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "tab_a3.tex"), "w").write("\n".join(T) + "\n")
    # A7 table
    T = ["\\begin{tabular}{@{}c r c c c c c@{}}", "\\toprule",
         "$z$ & $\\varepsilon$ & AUROC & AUROC$_{\\mathrm{YF}}$ & A3 TVD & A3 MI err. & A6 AUROC \\\\", "\\midrule"]
    for r in a7:
        eps = "$\\infty$" if not np.isfinite(r["epsilon_institution_level"]) else f"{r['epsilon_institution_level']:.1f}"
        T.append(f"{r['update_noise']:g} & {eps} & {r['test_auroc']:.3f} & {r['cohort_test_auroc']['YF']:.3f} & "
                 f"{r['A3_mean_tvd_cohort_attack']:.2f} & {100 * r['A3_mean_mi_rate_error']:.1f}\\% & {r['A6']['overall']['attack_auroc']:.3f} \\\\")
    T += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "tab_a7.tex"), "w").write("\n".join(T) + "\n")
    open(os.path.join(OUT, "results.tex"), "w").write("\n".join(lines) + "\n")
    print("wrote results.tex, tab_a3.tex, tab_a7.tex")


if __name__ == "__main__":
    main()
