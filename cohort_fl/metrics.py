import numpy as np


def auroc(y, p):
    """Area under the ROC curve (ties count one half); nan if one class is absent."""
    from scipy.stats import rankdata
    y = np.asarray(y)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def rate(a, b):
    a, b = float(a), float(b)
    return a / (a + b) if (a + b) > 0 else float("nan")
