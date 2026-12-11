"""Total variation distance (TVD) between institutions' cohort x diagnosis distributions."""
import numpy as np


def tvd(p, q):
    """0.5 * sum |p - q|, from 0 (identical) to 1 (no overlap)."""
    return 0.5 * float(np.abs(np.asarray(p, float) - np.asarray(q, float)).sum())


def normalise(c):
    c = np.asarray(c, float)
    s = c.sum()
    return c / s if s > 0 else c


def institution_tvds(counts_k, pooled):
    """counts_k, pooled: (4 cohorts, 2 diagnoses) count tables.

    Returns three distances of institution k from the pooled distribution:
      joint        over the 8 cohort x diagnosis cells
      demographic  over the 4 cohorts
      diagnosis    over MI vs normal
    """
    ck, cp = np.asarray(counts_k, float), np.asarray(pooled, float)
    return np.array([tvd(normalise(ck.ravel()), normalise(cp.ravel())),
                     tvd(normalise(ck.sum(1)), normalise(cp.sum(1))),
                     tvd(normalise(ck.sum(0)), normalise(cp.sum(0)))])


def mean_tvds(tables):
    """tables: {client: (4, 2) counts}. Mean of each TVD over institutions."""
    pooled = sum(tables.values())
    return np.mean([institution_tvds(t, pooled) for t in tables.values()], axis=0)
