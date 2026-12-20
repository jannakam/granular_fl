"""
What does "contribution" mean, and how does the picture change between
hospitals and patient groups?  Same federation, same model, same validation
loss; only the players differ.

    python exp_hospital_vs_group.py --backend numpy --data data_full --seeds 0 1 2 3 4
    python exp_hospital_vs_group.py --backend torch --data data_full --seeds 0 1 2 --players hospitals

Players
    hospitals  every combination S of the K hospitals trains a federated model
               on the hospitals in S (all their patients); 2^K - 1 models/seed.
    groups     every combination S of the 4 age-sex groups trains a federated
               model on the patients of S at every hospital; 15 models/seed.

Value  v(S) = L_V(untrained) - L_V(model trained on S)  (pooled validation set),
       and the AUROC gain as a second utility; averaged over seeds.

Definitions compared, for both kinds of player, from the same trained models
    data share        share of training patients
    MI share          share of training MI cases
    leave-one-out     v(all) - v(all without i)
    one-at-a-time     marginal gain in a fixed order; reported as the range over
                      all n! orders (the Shapley value is their mean)
    Shapley           exact, with bootstrap intervals over seeds
    Banzhaf           mean marginal gain over all 2^(n-1) coalitions without i

Bridge: if hospitals were credited only through the patients they hold, hospital
k's credit would be  sum_g (n_kg / n_g) * phi_g  (each group's Shapley value
split in proportion to where its patients are).  We compare this with the
hospital Shapley value.

Outputs  <results>/hospital_vs_group/<design>_<backend>/{hospital_vs_group.json, .md, coalitions_*.json}
"""
import argparse, json, os, sys, time
from itertools import combinations, permutations
from math import factorial
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl.cli import DESIGNS, backend_config, make_backend
from cohort_fl.cohorts import COHORTS, N_COHORTS
from cohort_fl.contribution import (coalition_table, evaluate, init_model, set_class_weight, train_fedavg)
from cohort_fl.data import load_design, pooled


# ------------------------------------------------------------ generic n-player values
def all_coalitions(players):
    return [tuple(S) for r in range(len(players) + 1) for S in combinations(players, r)]


def shapley_n(v, players):
    n, out = len(players), {}
    for i in players:
        rest = [p for p in players if p != i]
        out[i] = sum(factorial(len(S)) * factorial(n - len(S) - 1) / factorial(n)
                     * (v[tuple(sorted(S + (i,)))] - v[S]) for S in all_coalitions(rest))
    return out


def banzhaf_n(v, players):
    n, out = len(players), {}
    for i in players:
        rest = [p for p in players if p != i]
        out[i] = sum(v[tuple(sorted(S + (i,)))] - v[S] for S in all_coalitions(rest)) / 2 ** (n - 1)
    return out


def loo_n(v, players):
    full = tuple(players)
    return {i: v[full] - v[tuple(p for p in players if p != i)] for i in players}


def order_range_n(v, players):
    """min and max share each player receives over all n! one-at-a-time orders."""
    total = v[tuple(players)]
    lo, hi = {i: np.inf for i in players}, {i: -np.inf for i in players}
    for order in permutations(players):
        S = ()
        for i in order:
            Si = tuple(sorted(S + (i,)))
            s = (v[Si] - v[S]) / total
            lo[i], hi[i] = min(lo[i], s), max(hi[i], s)
            S = Si
    return lo, hi


def shares(d):
    tot = sum(d.values())
    return {k: (x / tot if tot else float("nan")) for k, x in d.items()}


def boot_shapley(per_seed, players, n_boot=2000, seed=0):
    """per_seed: list of {S: value}. 95% percentile interval of Shapley shares."""
    rng, m, rows = np.random.default_rng(seed), len(per_seed), []
    if m < 2:
        return {i: (float("nan"), float("nan")) for i in players}
    for _ in range(n_boot):
        idx = rng.integers(0, m, m)
        v = {S: float(np.mean([per_seed[j][S] for j in idx])) for S in per_seed[0]}
        sh = shares(shapley_n(v, players))
        rows.append([sh[i] for i in players])
    rows = np.array(rows)
    return {i: (float(np.percentile(rows[:, a], 2.5)), float(np.percentile(rows[:, a], 97.5)))
            for a, i in enumerate(players)}


# ------------------------------------------------------------ training the coalitions
def hospital_table(cfg, clients, backend, seeds, log=print):
    """{seed: {S (tuple of hospital ids): {"loss": v, "auroc": v}}}"""
    ids = sorted(clients)
    val = pooled(clients, "val")
    out = {}
    for s in seeds:
        t0 = time.time()
        base = evaluate(backend, init_model(backend, clients, s), val)
        out[s] = {(): {"loss": 0.0, "auroc": 0.0}}
        for S in all_coalitions(ids)[1:]:
            w = train_fedavg(cfg, {k: clients[k]["train"] for k in S}, backend, s)
            ev = evaluate(backend, w, val)
            out[s][S] = {"loss": base["loss"] - ev["loss"], "auroc": ev["auroc"] - base["auroc"]}
        log(f"  hospital coalitions trained for seed {s} ({time.time() - t0:.0f} s)")
    return out


def analyse(per_seed, players, data, mi):
    """per_seed: list of {S: {"loss","auroc"}}; data/mi: {player: count}."""
    res = {"players": [str(p) for p in players], "data_share": {}, "mi_share": {}}
    nd, nm = sum(data.values()), sum(mi.values())
    for p in players:
        res["data_share"][str(p)] = data[p] / nd
        res["mi_share"][str(p)] = mi[p] / nm
    for u in ("loss", "auroc"):
        seeds_u = [{S: r[S][u] for S in r} for r in per_seed]
        v = {S: float(np.mean([r[S] for r in seeds_u])) for S in seeds_u[0]}
        sh = shares(shapley_n(v, players))
        lo, hi = order_range_n(v, players)
        loo = loo_n(v, players)
        ci = boot_shapley(seeds_u, players) if u == "loss" else {p: (float("nan"),) * 2 for p in players}
        res[u] = {
            "v_all": v[tuple(players)],
            "shapley_share": {str(p): sh[p] for p in players},
            "shapley_ci": {str(p): ci[p] for p in players},
            "banzhaf_share": {str(p): x for p, x in shares(banzhaf_n(v, players)).items()},
            "loo_share_of_total": {str(p): loo[p] / v[tuple(players)] for p in players},
            "loo_sum_over_total": sum(loo.values()) / v[tuple(players)],
            "order_min": {str(p): lo[p] for p in players},
            "order_max": {str(p): hi[p] for p in players},
            "pull": {str(p): sh[p] / res["data_share"][str(p)] for p in players},
            "v": {",".join(map(str, S)): x for S, x in v.items()},
        }
    return res


def fmt(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"


def md_block(title, r, names):
    L = [f"## {title}", "",
         f"v(all) loss {r['loss']['v_all']:.4f}; leave-one-out values add up to "
         f"{100 * r['loss']['loo_sum_over_total']:.0f}% of v(all).", "",
         "| Player | Data | MI cases | LOO | One-at-a-time (min, max) | Shapley (95% CI) | Banzhaf | Shapley, AUROC | Pull |",
         "|---|---|---|---|---|---|---|---|---|"]
    for p in r["players"]:
        a, b = r["loss"], r["auroc"]
        L.append(f"| {names.get(p, p)} | {fmt(r['data_share'][p])} | {fmt(r['mi_share'][p])} | "
                 f"{fmt(a['loo_share_of_total'][p])} | {fmt(a['order_min'][p])}, {fmt(a['order_max'][p])} | "
                 f"{fmt(a['shapley_share'][p])} ({fmt(a['shapley_ci'][p][0])}, {fmt(a['shapley_ci'][p][1])}) | "
                 f"{fmt(a['banzhaf_share'][p])} | {fmt(b['shapley_share'][p])} | {a['pull'][p]:.2f} |")
    return L + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", default="random_one_skewed", choices=DESIGNS)
    ap.add_argument("--backend", default="numpy", choices=["numpy", "torch"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--players", nargs="+", default=["hospitals", "groups"], choices=["hospitals", "groups"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    backend = make_backend(a)
    clients = load_design(a.design, backend, a.data)
    set_class_weight(backend, clients)
    cfg = backend_config(a, backend, a.rounds)
    out = os.path.join(a.results, "hospital_vs_group", f"{a.design}_{a.backend}")
    os.makedirs(out, exist_ok=True)
    ids = sorted(clients)
    tr = {k: clients[k]["train"] for k in ids}
    res = {"design": a.design, "backend": a.backend, "seeds": a.seeds, "rounds": a.rounds,
           "pos_weight": backend.pos_weight}
    t0 = time.time()

    if "hospitals" in a.players:
        ht = hospital_table(cfg, clients, backend, a.seeds)
        json.dump({str(s): {",".join(map(str, S)): x for S, x in t.items()} for s, t in ht.items()},
                  open(os.path.join(out, "coalitions_hospitals.json"), "w"), indent=1)
        res["hospitals"] = analyse([ht[s] for s in a.seeds], ids,
                                   {k: len(tr[k]["y"]) for k in ids}, {k: int(tr[k]["y"].sum()) for k in ids})
        # composition matrix: fraction of group g's training patients held by hospital k
        comp = np.array([[np.sum(tr[k]["cohort"] == g) for g in range(N_COHORTS)] for k in ids], float)
        res["composition_counts"] = comp.tolist()

    if "groups" in a.players:
        gt = coalition_table(cfg, clients, backend, a.seeds)
        per_seed = [{S: {"loss": float(gt[S]["loss"][i]), "auroc": float(gt[S]["auroc"][i])} for S in gt}
                    for i in range(len(a.seeds))]
        json.dump([{",".join(map(str, S)): x for S, x in r.items()} for r in per_seed],
                  open(os.path.join(out, "coalitions_groups.json"), "w"), indent=1)
        y = np.concatenate([tr[k]["y"] for k in ids]); c = np.concatenate([tr[k]["cohort"] for k in ids])
        res["groups"] = analyse(per_seed, list(range(N_COHORTS)),
                                {g: int(np.sum(c == g)) for g in range(N_COHORTS)},
                                {g: int(np.sum((c == g) & (y == 1))) for g in range(N_COHORTS)})

    if "hospitals" in res and "groups" in res:
        comp = np.array(res["composition_counts"])
        frac = comp / comp.sum(0, keepdims=True)                      # k x g
        phi_g = np.array([res["groups"]["loss"]["shapley_share"][str(g)] for g in range(N_COHORTS)])
        pred = frac @ phi_g
        actual = np.array([res["hospitals"]["loss"]["shapley_share"][str(k)] for k in ids])
        res["bridge"] = {"predicted_from_groups": {str(k): float(p) for k, p in zip(ids, pred)},
                         "hospital_shapley": {str(k): float(x) for k, x in zip(ids, actual)},
                         "mean_abs_diff": float(np.mean(np.abs(pred - actual))),
                         "corr": float(np.corrcoef(pred, actual)[0, 1])}
    res["seconds"] = time.time() - t0
    json.dump(res, open(os.path.join(out, "hospital_vs_group.json"), "w"), indent=1)

    gnames = {str(g): COHORTS[g] for g in range(N_COHORTS)}
    hnames = {str(k): f"Hospital {k}" for k in ids}
    L = [f"# Hospital vs group contribution - {a.design}, {a.backend}, seeds {a.seeds}", "",
         "Shares in %. LOO = leave-one-out as a share of v(all). One-at-a-time: range over all orders.", ""]
    if "hospitals" in res:
        L += md_block("Hospitals as players", res["hospitals"], hnames)
    if "groups" in res:
        L += md_block("Age-sex groups as players", res["groups"], gnames)
    if "bridge" in res:
        b = res["bridge"]
        L += ["## Hospital credit predicted from group credit", "",
              "| Hospital | Predicted from groups | Hospital Shapley |", "|---|---|---|"]
        L += [f"| {k} | {fmt(b['predicted_from_groups'][str(k)])} | {fmt(b['hospital_shapley'][str(k)])} |" for k in ids]
        L += ["", f"Mean absolute difference {100 * b['mean_abs_diff']:.1f} points, correlation {b['corr']:.2f}.", ""]
    L += [f"Total time {res['seconds'] / 60:.1f} min."]
    open(os.path.join(out, "hospital_vs_group.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
