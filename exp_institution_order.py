"""
INSTITUTION TRAINING ORDER — how much does the order in which institutions
train move the global model and the cohort contribution estimates, under
balanced, moderate and severe demographic skew?

    python exp_institution_order.py --backend numpy --synthetic          # a few minutes, no data
    python exp_institution_order.py --orders 6 --seeds 0 --no-shapley    # CNN: start small

Scenarios (Step 1 designs): demo_balanced (same age/sex mix everywhere),
demo_moderate (every institution has all four groups in somewhat different
amounts), demo_severe (specialised institutions: women only, men only, older
only, young only, cardiac centre, community clinic).

Training modes (cohort_fl/ordering.py):
  fedavg      parallel FedAvg as on main: order cannot matter (control)
  sequential  the model is passed institution to institution each round
  staggered   FedAvg with institutions joining one at a time

For each scenario x mode it trains the model under several institution orders
(each institution comes last equally often) and seeds, and reports the spread
across orders of:
  - global model test AUROC, overall and per cohort
  - the Step 4 contribution estimate (gradient alignment, noise-free)
  - the Shapley contribution (16 coalitions retrained under the same order)
plus the order-averaged Shapley value, which is order-free by construction.

Outputs  results/institution_order/<backend>[-synthetic]/institution_order.json, .md
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl.cli import add_data_source, backend_config, load_clients, make_backend
from cohort_fl.cohorts import COHORTS, N_COHORTS
from cohort_fl import contribution as C
from cohort_fl.data import pooled, restrict
from cohort_fl.ordering import MODES, balanced_orders, train_ordered
from cohort_fl.protocol import oracle_eval

SCENARIOS = ["random_one_skewed"]          # earlier: demo_balanced, demo_moderate, demo_severe (pass --designs)


def one_run(cfg, clients, backend, mode, order, seed, shapley):
    tr, val = pooled(clients, "train"), pooled(clients, "val")
    ts = {k: clients[k]["train"] for k in clients}
    w0 = C.init_model(backend, clients, seed)
    per_round = []

    def on_round(t, w, delta):
        d = -backend.directional(w, tr["X"], tr["y"], delta).astype(np.float64)
        c = np.zeros(N_COHORTS)
        np.add.at(c, tr["cohort"], d)
        per_round.append(c)

    w = train_ordered(cfg, ts, backend, seed, mode, order, w0, on_round=on_round)
    ev = oracle_eval(backend, w, pooled(clients, "test"))
    out = {"auroc": ev["auroc"], "cohort_auroc": [ev["cohorts"][c]["auroc"] for c in COHORTS],
           "cohort_sensitivity": [ev["cohorts"][c]["sensitivity"] for c in COHORTS],
           "grad_sum": C.share(np.sum(per_round, 0))}
    if shapley:
        base = C.evaluate(backend, w0, val)["loss"]
        v = {(): 0.0, C.ALL: base - C.evaluate(backend, w, val)["loss"]}
        for S in C.COALITIONS:
            if S and S != C.ALL:
                tsS = {k: restrict(clients[k]["train"], S) for k in clients}
                v[S] = base - C.evaluate(backend, train_ordered(cfg, tsS, backend, seed, mode, order, w0), val)["loss"]
        out["phi"] = C.shapley(v)
    return out


def summarise(runs, shapley):
    """runs: list over orders of lists over seeds."""
    m = lambda key: np.array([np.mean([r[key] for r in seeds], 0) for seeds in runs])   # (orders, ...)
    au, cau, gs = m("auroc"), m("cohort_auroc"), m("grad_sum")
    out = {"n_orders": len(runs), "auroc_mean": float(au.mean()), "auroc_min": float(au.min()),
           "auroc_max": float(au.max()), "auroc_sd": float(au.std()),
           "cohort_auroc_mean": cau.mean(0).tolist(), "cohort_auroc_min": cau.min(0).tolist(),
           "cohort_auroc_max": cau.max(0).tolist(),
           "grad_sum_mean": gs.mean(0).tolist(), "grad_sum_min": gs.min(0).tolist(), "grad_sum_max": gs.max(0).tolist(),
           "grad_sum_kendalls_w": C.kendalls_w([C.ranks(r) for r in gs]) if len(gs) > 1 else None}
    if shapley:
        ph = m("phi")
        sh = np.array([C.share(p) for p in ph])
        out.update({"shapley_share_mean": sh.mean(0).tolist(), "shapley_share_min": sh.min(0).tolist(),
                    "shapley_share_max": sh.max(0).tolist(), "phi_mean": ph.mean(0).tolist(),
                    "phi_min": ph.min(0).tolist(), "phi_max": ph.max(0).tolist(),
                    "order_averaged_share": C.share(ph.mean(0)).tolist(),
                    "shapley_kendalls_w": C.kendalls_w([C.ranks(r) for r in ph]) if len(ph) > 1 else None})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs", nargs="+", default=SCENARIOS)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--backend", default="torch", choices=["torch", "numpy"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--orders", type=int, default=12, help="institution orders per mode (multiple of 6 keeps 'last' balanced)")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--local-epochs", type=int, default=None,
                    help="local epochs per institution per round (more = more drift towards each institution)")
    ap.add_argument("--tag", default="", help="suffix for the output folder")
    ap.add_argument("--no-shapley", action="store_true", help="skip coalition retraining (15x cheaper)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default=None)
    add_data_source(ap)
    a = ap.parse_args()
    backend = make_backend(a)
    shap = not a.no_shapley
    t0 = time.time()
    res = {"backend": a.backend, "synthetic": a.synthetic, "seeds": a.seeds, "rounds": a.rounds,
           "local_epochs": a.local_epochs or backend.defaults["local_epochs"], "scenarios": {}}
    for d in a.designs:
        a.design = d
        clients = load_clients(a, backend)
        cfg = backend_config(a, backend, a.rounds)
        if a.local_epochs:
            cfg.local_epochs = a.local_epochs
        C.set_class_weight(backend, clients)
        ids = sorted(clients)
        orders = balanced_orders(ids, a.orders)
        sc = {"institution_cohort_counts": {k: np.bincount(clients[k]["train"]["cohort"], minlength=N_COHORTS).tolist()
                                            for k in ids}, "modes": {}}
        for mode in a.modes:
            ords = orders[:1] if mode == "fedavg" else orders
            runs = [[one_run(cfg, clients, backend, mode, o, s, shap) for s in a.seeds] for o in ords]
            S = summarise(runs, shap)
            S["orders"] = [list(map(int, o)) for o in ords]
            if mode == "sequential":       # who trains last leaves the strongest mark
                S["cohort_auroc_by_last"] = {
                    int(k): np.mean([np.mean([r["cohort_auroc"] for r in seeds], 0)
                                     for o, seeds in zip(ords, runs) if o[-1] == k], 0).tolist()
                    for k in ids if any(o[-1] == k for o in ords)}
            sc["modes"][mode] = S
            print(f"{d} {mode}: AUROC {S['auroc_min']:.3f}-{S['auroc_max']:.3f} over {len(ords)} orders "
                  f"({time.time() - t0:.0f}s)", flush=True)
        res["scenarios"][d] = sc
    res["seconds"] = time.time() - t0
    out = os.path.join(a.results, "institution_order", a.backend + ("-synthetic" if a.synthetic else "") + a.tag)
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "institution_order.json"), "w"), indent=1, default=float)
    md = report(res)
    open(os.path.join(out, "institution_order.md"), "w").write(md)
    print(md)
    print(f"wrote {out}/institution_order.json, institution_order.md")


def report(r):
    p = lambda x: f"{100 * x:.1f}%"
    rng = lambda lo, hi: f"{p(lo)}–{p(hi)}"
    L = [f"# Institution training order ({r['backend']}{', synthetic data' if r['synthetic'] else ''})", "",
         f"Seeds {r['seeds']}, {r['rounds']} rounds, {r.get('local_epochs', 1)} local epoch(s), DP noise off. Each row's range is over institution orders "
         "(each institution trains last equally often); fedavg is the order-free control.", "",
         "## Summary: how far order moves things", "",
         "| Scenario | Mode | Test AUROC range | Widest cohort AUROC range | Shapley ranking agreement (Kendall's W) | Step 4 ranking agreement |",
         "|---|---|---|---|---|---|"]
    for d, sc in r["scenarios"].items():
        for mode, S in sc["modes"].items():
            width = np.array(S["cohort_auroc_max"]) - np.array(S["cohort_auroc_min"])
            z = int(np.argmax(width))
            kw = lambda x: "—" if x is None else f"{x:.2f}"
            L.append(f"| {d} | {mode} | {S['auroc_min']:.3f}–{S['auroc_max']:.3f} | {COHORTS[z]} "
                     f"{S['cohort_auroc_min'][z]:.3f}–{S['cohort_auroc_max'][z]:.3f} | "
                     f"{kw(S.get('shapley_kendalls_w'))} | {kw(S.get('grad_sum_kendalls_w'))} |")
    L += ["", "Kendall's W = 1 means every order ranks the cohorts the same way.", ""]
    for d, sc in r["scenarios"].items():
        L += [f"## {d}", "", "Training records per institution (YM / OM / YF / OF): " +
              "; ".join(f"{k}: {'/'.join(map(str, v))}" for k, v in sc["institution_cohort_counts"].items()), ""]
        for mode, S in sc["modes"].items():
            if mode == "fedavg":
                continue
            L += [f"### {mode}", "", "| Cohort | Test AUROC range | Step 4 share range | Shapley share range | Order-averaged Shapley share |",
                  "|---|---|---|---|---|"]
            for z, c in enumerate(COHORTS):
                sh = (rng(S["shapley_share_min"][z], S["shapley_share_max"][z]), p(S["order_averaged_share"][z])) \
                    if "shapley_share_min" in S else ("—", "—")
                L.append(f"| {c} | {S['cohort_auroc_min'][z]:.3f}–{S['cohort_auroc_max'][z]:.3f} | "
                         f"{rng(S['grad_sum_min'][z], S['grad_sum_max'][z])} | {sh[0]} | {sh[1]} |")
            if "cohort_auroc_by_last" in S:
                L += ["", "Cohort test AUROC by which institution trains last in each round:", "",
                      "| Last institution | " + " | ".join(COHORTS) + " |", "|---|" + "---|" * N_COHORTS]
                for k, v in S["cohort_auroc_by_last"].items():
                    L.append(f"| {k} | " + " | ".join(f"{x:.3f}" for x in v) + " |")
            L.append("")
        f = sc["modes"].get("fedavg")
        if f and "shapley_share_mean" in f:
            L += ["Parallel FedAvg (order-free) Shapley share: " +
                  ", ".join(f"{c} {p(f['shapley_share_mean'][z])}" for z, c in enumerate(COHORTS)) +
                  f"; test AUROC {f['auroc_mean']:.3f}.", ""]
    L += [f"Run time {r['seconds'] / 60:.1f} min."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
