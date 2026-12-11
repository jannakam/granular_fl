"""Shared command-line options and result paths."""
import os

DESIGNS = ["realistic", "controlled_even", "controlled_mild", "controlled_moderate", "controlled_severe"]


def add_common(ap):
    ap.add_argument("--design", default="realistic", choices=DESIGNS)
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
