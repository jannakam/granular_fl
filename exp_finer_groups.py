"""
FINER GROUPS: exact group Shapley with 8 groups (sex x 4 age bands), and how well
permutation sampling approximates it when exact computation gets expensive.

    python exp_finer_groups.py --backend numpy --design random_one_skewed --seeds 0 1 2 --data data_full

Age bands <45, 45-54, 55-64, 65+, so the first two together are the paper's
'younger' groups. 2^8 = 256 coalitions per seed (255 retrained models).

Outputs  results/finer_groups/<design>/<backend>/finer_groups.json, .md
"""
import argparse, copy, json, os, sys, time
from itertools import combinations
from math import factorial
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl.cli import DESIGNS, add_data_source, backend_config, load_clients, make_backend
from cohort_fl import contribution as C
from cohort_fl.data import pooled

BANDS = [0, 45, 55, 65, 200]
NAMES = [f"{s}{b}" for s in ("M", "F") for b in ("<45", "45-54", "55-64", "65+")]


def regroup(clients, records):
    r = records.set_index("ecg_id")
    out = copy.deepcopy(clients)
    for c in out.values():
        for part in ("train", "val", "test"):
            ids = c[part]["ecg_id"]
            sex, age = r.loc[ids, "sex"].to_numpy(), r.loc[ids, "age"].to_numpy()
            band = np.digitize(age, BANDS[1:-1])
            c[part]["cohort"] = (sex * 4 + band).astype(np.int64)
    return out


def shapley_n(v, n):
    phi = np.zeros(n)
    for S, val in v.items():
        for g in range(n):
            if g in S:
                continue
            Sg = tuple(sorted(S + (g,)))
            phi[g] += factorial(len(S)) * factorial(n - len(S) - 1) / factorial(n) * (v[Sg] - val)
    return phi


def mc(v, n, k, rng):
    phi, used = np.zeros(n), set()
    for _ in range(k):
        S, prev = (), v[()]
        for g in rng.permutation(n):
            S = tuple(sorted(S + (int(g),)))
            used.add(S)
            phi[g] += v[S] - prev
            prev = v[S]
    return phi / k, len(used)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", default="random_one_skewed", choices=DESIGNS)
    ap.add_argument("--backend", default="numpy", choices=["torch", "numpy"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=500)
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default=None)
    add_data_source(ap)
    a = ap.parse_args()
    backend = make_backend(a)
    cfg = backend_config(a, backend, a.rounds)
    clients = regroup(load_clients(a, backend), pd.read_csv(os.path.join(a.data, "records.csv")))
    C.set_class_weight(backend, clients)
    n = len(NAMES)
    tr = pooled(clients, "train")
    ds = np.bincount(tr["cohort"], minlength=n) / len(tr["cohort"])
    mi = np.array([tr["y"][tr["cohort"] == g].sum() for g in range(n)])
    val = pooled(clients, "val")
    coal = [S for r in range(n + 1) for S in combinations(range(n), r)]
    t0 = time.time()
    vs = {S: [] for S in coal}
    for s in a.seeds:
        w0 = C.init_model(backend, clients, s)
        L0 = float(backend.losses(w0, val["X"], val["y"]).mean())
        for S in coal:
            if not S:
                vs[S].append(0.0)
                continue
            ts = {k: {kk: vv[np.isin(clients[k]["train"]["cohort"], S)] for kk, vv in clients[k]["train"].items()}
                  for k in clients}
            w = C.train_fedavg(cfg, ts, backend, s)
            vs[S].append(L0 - float(backend.losses(w, val["X"], val["y"]).mean()))
        print(f"seed {s} done, {time.time() - t0:.0f} s", flush=True)
    mean_v = {S: float(np.mean(x)) for S, x in vs.items()}
    phi = shapley_n(mean_v, n)
    share = phi / phi.sum()
    per_seed = np.array([shapley_n({S: x[i] for S, x in vs.items()}, n) for i in range(len(a.seeds))])
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(2000):
        idx = rng.integers(0, len(a.seeds), len(a.seeds))
        p = shapley_n({S: float(np.mean(np.array(x)[idx])) for S, x in vs.items()}, n)
        boot.append(p / p.sum())
    lo, hi = np.percentile(boot, 2.5, 0), np.percentile(boot, 97.5, 0)
    samp = []
    for k in (1, 2, 5, 10, 20, 40, 80):
        maes, low, used = [], [], []
        for _ in range(a.repeats):
            p, u = mc(mean_v, n, k, rng)
            sh = p / p.sum()
            maes.append(100 * np.mean(np.abs(sh - share)))
            low.append(int(np.argmin(sh)) == int(np.argmin(share)))
            used.append(u)
        samp.append({"orders": k, "runs_per_seed": float(np.mean(used)), "mae_pts": float(np.mean(maes)),
                     "mae_pts_p90": float(np.percentile(maes, 90)), "lowest_group_found": float(np.mean(low))})
    res = {"groups": NAMES, "data_share": ds.tolist(), "n_mi": mi.tolist(), "share": share.tolist(),
           "share_ci": [lo.tolist(), hi.tolist()], "pull": (share / ds).tolist(), "seeds": a.seeds,
           "phi_per_seed": per_seed.tolist(), "exact_runs_per_seed": len(coal) - 1, "sampling": samp,
           "seconds": time.time() - t0, "v_all": mean_v[tuple(range(n))]}
    out = os.path.join(a.results, "finer_groups", a.design, a.backend)
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "finer_groups.json"), "w"), indent=1)
    L = [f"# Finer groups (8) — {a.design} ({a.backend}), seeds {a.seeds}", "",
         "| Group | Data share | MI cases | Shapley share (95% CI) | Pull |", "|---|---|---|---|---|"]
    for g in range(n):
        L.append(f"| {NAMES[g]} | {100 * ds[g]:.1f}% | {mi[g]} | {100 * share[g]:.1f} ({100 * lo[g]:.1f}, {100 * hi[g]:.1f}) | "
                 f"{share[g] / ds[g]:.2f} |")
    L += ["", f"Exact: {len(coal) - 1} training runs per seed.", "",
          "| Sampled orders | Runs per seed | Mean abs. error (pts) | 90th pct error | Lowest group found |",
          "|---|---|---|---|---|"]
    for r in samp:
        L.append(f"| {r['orders']} | {r['runs_per_seed']:.0f} | {r['mae_pts']:.1f} | {r['mae_pts_p90']:.1f} | "
                 f"{100 * r['lowest_group_found']:.0f}% |")
    L.append(f"\nRun time {res['seconds'] / 60:.1f} min.")
    open(os.path.join(out, "finer_groups.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
