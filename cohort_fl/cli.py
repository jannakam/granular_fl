"""Shared command-line options and result paths."""
import os

DESIGNS = ["realistic", "controlled_even", "controlled_mild", "controlled_moderate", "controlled_severe",
           "demo_balanced", "demo_moderate", "demo_severe", "random_iid", "random_one_skewed"]


def add_common(ap):
    ap.add_argument("--design", default="random_one_skewed", choices=DESIGNS)
    ap.add_argument("--backend", default="torch", choices=["torch", "numpy"],
                    help="torch = the CNN (thesis model); numpy = fast logistic model for checks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default=None, help="torch only: cuda, mps or cpu (default: best available)")
    return ap


def make_backend(a):
    from .backends import get_backend
    return get_backend(a.backend, device=a.device) if a.backend == "torch" else get_backend(a.backend)


def run_dir(a):
    d = os.path.join(a.results, a.design, f"{a.backend}_seed{a.seed}")
    os.makedirs(d, exist_ok=True)
    return d


def add_data_source(ap):
    ap.add_argument("--synthetic", action="store_true",
                    help="use synthetic stand-in data (numpy backend only) instead of the PTB-XL files")
    return ap


def load_clients(a, backend):
    """Real PTB-XL design, or the synthetic stand-in with the same counts and partitions."""
    if getattr(a, "synthetic", False):
        if a.backend != "numpy":
            raise SystemExit("--synthetic needs --backend numpy (synthetic records are features, not ECG signals)")
        from .synthetic import load_synthetic
        return load_synthetic(a.design, seed=0)
    from .data import load_design
    return load_design(a.design, backend, a.data)


def backend_config(a, backend, rounds):
    """A protocol Config with the backend's default hyperparameters (no DP noise)."""
    from .protocol import Config
    d = backend.defaults
    return Config(design=a.design, backend=a.backend, seed=0, rounds=rounds, local_epochs=d["local_epochs"],
                  lr=d["lr"], batch_size=d["batch_size"], noise=0.0, clip=d["clip"], monitor_every=0)
