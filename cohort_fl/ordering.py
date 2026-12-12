"""
Institution training order.

Plain FedAvg trains every institution in parallel from the same global model
each round, so the order of institutions cannot change the result. Order
enters when training is not fully parallel:

  sequential   cyclic (institutional incremental) learning: each round the
               model is passed from institution to institution in a fixed
               order, each training it for one local epoch. The institution
               that trains last in each round leaves the strongest mark.
  staggered    FedAvg, but institutions join one at a time, in the given order,
               every `join_every` rounds (e.g. hospitals signing up over time).
               Early joiners shape the model before the others arrive.
  fedavg       the parallel protocol as on main; order-free control.

Each mode can also feed the Step 4 measurement (gradient alignment per cohort)
through on_round, and is used unchanged to retrain coalitions for Shapley.
"""
from dataclasses import replace
import numpy as np

from .protocol import fedavg_round
from .secagg import SecureAggregator

MODES = ("fedavg", "sequential", "staggered")


def train_ordered(cfg, train_sets, backend, seed, mode, order, w0, join_every=None, on_round=None):
    c = replace(cfg, seed=seed)
    ids = sorted(train_sets)
    sa = SecureAggregator(ids, seed=seed + 1)
    K = len(ids)
    join_every = join_every or max(1, cfg.rounds // (2 * K))     # all joined by mid-training
    empty = {k: {f: v[:0] for f, v in train_sets[k].items()} for k in ids}
    w = w0.copy()
    for t in range(cfg.rounds):
        if mode == "fedavg":
            delta = fedavg_round(w, t, train_sets, backend, c, sa)
        elif mode == "staggered":
            joined = set(order[: min(K, 1 + t // join_every)])
            ts = {k: (train_sets[k] if k in joined else empty[k]) for k in ids}
            delta = fedavg_round(w, t, ts, backend, c, sa)
        elif mode == "sequential":
            v = w
            for k in order:
                s = train_sets[k]
                if len(s["y"]):
                    rng = np.random.default_rng([seed, t, k])
                    v = backend.train_local(v, s["X"], s["y"], cfg.local_epochs, cfg.lr, cfg.batch_size, rng)
            delta = v - w
        else:
            raise ValueError(mode)
        if on_round is not None:
            on_round(t, w, delta)
        w = w + delta
    return w


def balanced_orders(ids, n, seed=0):
    """n institution orders; each institution comes last (and first) equally often."""
    rng = np.random.default_rng([seed, 606])
    K, out = len(ids), []
    for j in range(n):
        base = list(rng.permutation(ids))
        last = ids[j % K]
        i = base.index(last)
        out.append(tuple(base[i + 1:] + base[: i + 1]))           # rotate: `last` goes last
    return out
