"""
Run this first, after Step 1. Checks the installation, the data, and the CNN,
and estimates how long the experiments will take on this machine.

    python check_setup.py                    # all checks + timing (about 1-3 minutes)
    python check_setup.py --calibrate        # also suggest --clip for Step 4

Checks
  1. packages and data files
  2. secure aggregation sums are exact and a single masked message looks random
  3. DP accountant, AUROC, cohort mapping, TVD
  4. numpy model: per-record directional derivative matches finite differences
  5. CNN (PyTorch): output shape; forward-mode derivative matches finite
     differences and explicit per-record gradients; local training lowers the
     loss; training is reproducible with the same seed
  6. timing: one local epoch on the largest institution -> projected run times
"""
import argparse, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OK, FAIL = "  ok  ", "  FAIL"
failures = []


def check(name, cond, detail=""):
    print(f"{OK if cond else FAIL} {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(name)


def components():
    from cohort_fl.secagg import SecureAggregator
    from cohort_fl.privacy import Accountant
    from cohort_fl.metrics import auroc
    from cohort_fl.cohorts import cohort_index
    from cohort_fl.skew import institution_tvds
    rng = np.random.default_rng(0)
    sa = SecureAggregator([1, 2, 3, 4, 5, 6], seed=3)
    vecs = [rng.normal(0, 100, 500) for _ in range(6)]
    total = sa.aggregate([sa.mask(k, v, "t") for k, v in zip(sa.ids, vecs)], "t")
    err = float(np.max(np.abs(total - np.sum(vecs, 0))))
    check("secure aggregation: masked sum equals true sum", err < 1e-5, f"max error {err:.1e}")
    single = SecureAggregator.decode(sa.mask(1, vecs[0], "u"))
    check("secure aggregation: one masked message is uncorrelated with its data",
          abs(np.corrcoef(single, vecs[0])[0, 1]) < 0.15)
    a = Accountant()
    for i in range(33):
        a.add(str(i), 5.0)
    check("DP accountant", 5 < a.epsilon(1e-5) < 8, f"33 releases at z=5 -> epsilon {a.epsilon(1e-5):.2f}")
    y = rng.integers(0, 2, 2000); p = rng.random(2000) + 0.3 * y
    exact = np.mean(p[y == 1][:, None] > p[y == 0][None, :])
    check("AUROC", abs(auroc(y, p) - exact) < 1e-9)
    check("cohort mapping", list(cohort_index([0, 0, 1, 1], [30, 55, 54, 80])) == [0, 1, 2, 3])
    t = institution_tvds([[10, 0], [0, 0], [0, 0], [0, 0]], [[10, 0], [0, 0], [0, 0], [0, 10]])
    check("TVD", np.allclose(t, [0.5, 0.5, 0.5]), str(t))


def numpy_backend():
    from cohort_fl.backends import NumpyBackend
    b = NumpyBackend(); b.pos_weight = 2.0
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 9)).astype(np.float32); y = (rng.random(50) > 0.6).astype(np.float32)
    w = rng.normal(size=9).astype(np.float32) * 0.3; d = rng.normal(size=9).astype(np.float32)
    h = 1e-3
    fd = (b.losses(w + h * d, X, y).astype(float) - b.losses(w - h * d, X, y)) / (2 * h)
    check("numpy model: directional derivative = finite difference",
          np.allclose(b.directional(w, X, y, d), fd, rtol=1e-2, atol=1e-3))


def torch_backend(a, clients):
    try:
        import torch
    except ImportError:
        check("PyTorch installed", False, "pip install torch  (needed for the CNN)")
        return None
    from cohort_fl.backends import TorchBackend
    print(f"       PyTorch {torch.__version__}")
    b = TorchBackend(device=a.device)
    print(f"       device: {b.device}")
    tr = max(clients.values(), key=lambda c: len(c["train"]["y"]))["train"]
    X, y = tr["X"][:48], tr["y"][:48]
    b.pos_weight = 1.6
    w = b.init(0)
    n_par = w.size
    check("CNN builds", True, f"{n_par:,} parameters, input {X.shape[1:]}")
    p = b.predict_proba(w, X)
    check("CNN output: one probability per ECG", p.shape == (len(X),) and np.all((p >= 0) & (p <= 1)))

    rng = np.random.default_rng(0)
    w1 = b.train_local(w, X, y, 1, 1e-3, 16, np.random.default_rng(5))
    delta = w1 - w
    fd = b._directional_fd(w, X, y, delta)
    try:
        jv = b._directional_jvp(w, X, y, delta)
        rel = float(np.max(np.abs(jv - fd)) / (np.max(np.abs(fd)) + 1e-12))
        check("CNN: forward-mode derivative matches finite differences", rel < 2e-2, f"max relative difference {rel:.1e}")
    except Exception as e:
        print(f"  note  forward-mode autodiff unavailable here ({type(e).__name__}); Step 4 will use finite differences")
        jv = fd
    # explicit per-record gradients for a few records
    b._set(w); b.model.eval()
    dt = torch.as_tensor(delta, device=b.device)
    expl = []
    for i in range(4):
        b.model.zero_grad()
        b._loss(b.model(b._t(X[i:i + 1])), b._t(y[i:i + 1])).sum().backward()
        g = torch.cat([q.grad.reshape(-1) for q in b.model.parameters()])
        expl.append(float(g @ dt))
    rel = float(np.max(np.abs(np.array(expl) - jv[:4])) / (np.max(np.abs(expl)) + 1e-12))
    check("CNN: derivative matches explicit per-record gradients", rel < 2e-2, f"max relative difference {rel:.1e}")

    l0 = b.losses(w, X, y).mean()
    w5 = b.train_local(w, X, y, 5, 1e-3, 16, np.random.default_rng(1))
    check("CNN: local training lowers the loss", b.losses(w5, X, y).mean() < l0,
          f"{l0:.3f} -> {b.losses(w5, X, y).mean():.3f}")
    wa = b.train_local(w, X, y, 1, 1e-3, 16, np.random.default_rng(2))
    wb = b.train_local(w, X, y, 1, 1e-3, 16, np.random.default_rng(2))
    diff = float(np.max(np.abs(wa - wb)))
    check("CNN: same seed gives the same model", diff < 1e-5 or b.device.type != "cpu",
          f"max difference {diff:.1e}" + ("" if b.device.type == "cpu" else "; GPUs may differ slightly"))
    return b


def timing(b, clients, rounds):
    big = max(clients.values(), key=lambda c: len(c["train"]["y"]))["train"]
    n_all = sum(len(c["train"]["y"]) for c in clients.values())
    w = b.init(0, big["X"].reshape(len(big["X"]), -1).shape[1])
    t0 = time.time()
    w1 = b.train_local(w, big["X"], big["y"], 1, b.defaults["lr"], b.defaults["batch_size"], np.random.default_rng(0))
    t_train = (time.time() - t0) / len(big["y"])
    t0 = time.time()
    b.directional(w, big["X"], big["y"], w1 - w)
    t_dir = (time.time() - t0) / len(big["y"])
    per_round = n_all * (t_train + t_dir)
    fed = rounds * per_round
    ref = 7 * rounds * n_all * t_train
    print(f"       {1000 * t_train:.2f} ms per ECG per local epoch, {1000 * t_dir:.2f} ms per ECG for Step 4")
    print(f"       projected with {rounds} rounds on this design ({n_all} training ECGs):")
    print(f"         step3_local_models.py (10 epochs)      ~{10 * n_all * 2 * t_train / 60:.0f} min")
    print(f"         step2_5_federated.py                   ~{fed / 60:.0f} min")
    print(f"         step7_reference_shapley.py             ~{ref / 60:.0f} min")


def calibrate(b, clients, cfg_lr, cfg_bs):
    from cohort_fl.protocol import Config, fedavg_round
    from cohort_fl.secagg import SecureAggregator
    ids = sorted(clients)
    cfg = Config(lr=cfg_lr, batch_size=cfg_bs)
    tr = {k: clients[k]["train"] for k in ids}
    ys = np.concatenate([tr[k]["y"] for k in ids])
    b.pos_weight = round(float((ys == 0).sum() / max((ys == 1).sum(), 1)), 1)
    w = b.init(0, tr[ids[0]]["X"].reshape(len(tr[ids[0]]["X"]), -1).shape[1])
    delta = fedavg_round(w, 0, tr, b, cfg, SecureAggregator(ids))
    nd = float(np.linalg.norm(delta))
    v = np.concatenate([np.abs(b.directional(w, tr[k]["X"], tr[k]["y"], delta)) / nd for k in ids])
    q = np.percentile(v, [50, 90, 95, 99])
    print(f"       |grad L_i . update direction| per record after round 1: median {q[0]:.3g}, "
          f"90th {q[1]:.3g}, 95th {q[2]:.3g}, 99th {q[3]:.3g}")
    print(f"       suggested: --clip {q[2]:.2g}  (95th percentile: clips few records, keeps the noise small)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--design", default="realistic")
    ap.add_argument("--backend", default="torch", choices=["torch", "numpy"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args()

    print("1. packages and data")
    for m in ("numpy", "pandas", "scipy"):
        try:
            __import__(m); check(f"{m} installed", True)
        except ImportError:
            check(f"{m} installed", False, f"pip install {m}")
    need = ["records.csv", "signals_100hz.npz", f"partitions/{a.design}/assignment.csv"]
    for f in need:
        check(f"data/{f}", os.path.exists(os.path.join(a.data, f)),
              "" if os.path.exists(os.path.join(a.data, f)) else "run step1_download.py and step1_partition.py")
    if failures:
        sys.exit("\nfix the items above first")

    print("\n2-3. protocol components")
    components()
    print("\n4. numpy model")
    numpy_backend()

    from cohort_fl.backends import NumpyBackend
    from cohort_fl.data import load_design
    print(f"\n5. CNN" if a.backend == "torch" else "\n5. CNN (skipped: --backend numpy)")
    b = None
    if a.backend == "torch":
        try:
            import torch  # noqa: F401
            from cohort_fl.backends import TorchBackend
            clients = load_design(a.design, TorchBackend(device=a.device), a.data)
            b = torch_backend(a, clients)
        except ImportError:
            check("PyTorch installed", False, "pip install torch")
    if b is None:
        b = NumpyBackend()
        clients = load_design(a.design, b, a.data)

    print(f"\n6. timing ({b.name} model on {a.design})")
    timing(b, clients, a.rounds)
    if a.calibrate:
        print(f"\n   clip calibration ({b.name} model)")
        calibrate(b, clients, b.defaults["lr"], b.defaults["batch_size"])

    print("\n" + ("all checks passed" if not failures else f"{len(failures)} check(s) failed: {failures}"))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
