"""omnikit.conformal — split & Mondrian conformal prediction primitives.

Given per-sample class probabilities from ANY classifier, these functions build
finite-sample-coverage prediction sets. Kept classifier-agnostic and
dependency-light (numpy only) so the conformal layer can wrap any model.

Nonconformity score = 1 - p(true class). The conformal quantile uses the
finite-sample correction ceil((n+1)(1-alpha))/n; Mondrian (class-conditional)
calibration uses a separate threshold per true class.
"""
from __future__ import annotations

import numpy as np


def nonconformity(proba, y):
    """1 - p(true class) for each calibration sample."""
    proba = np.asarray(proba, dtype=float)
    y = np.asarray(y, dtype=int)
    return 1.0 - proba[np.arange(len(y)), y]


def conformal_quantile(scores, alpha):
    """Finite-sample conformal quantile of nonconformity scores."""
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(scores[k - 1])


def mondrian_quantiles(proba, y, alpha):
    """Per-class (Mondrian) thresholds; classes with no calibration data reuse the global one."""
    y = np.asarray(y, dtype=int)
    glob = conformal_quantile(nonconformity(proba, y), alpha)
    q = {}
    for c in np.unique(y):
        s = nonconformity(proba[y == c], y[y == c])
        q[int(c)] = conformal_quantile(s, alpha) if len(s) else glob
    return q


def prediction_sets(proba, q):
    """Set membership: include class c iff 1 - p_c <= q_c (q may be scalar or per-class dict)."""
    proba = np.asarray(proba, dtype=float)
    if isinstance(q, dict):
        thr = np.array([q[int(c)] for c in range(proba.shape[1])])
    else:
        thr = np.full(proba.shape[1], float(q))
    return (1.0 - proba) <= (thr[None, :] + 1e-12)


def coverage(sets, y):
    """Empirical coverage: fraction of samples whose true class is in the set."""
    sets = np.asarray(sets, dtype=bool)
    y = np.asarray(y, dtype=int)
    return float(sets[np.arange(len(y)), y].mean())


def avg_set_size(sets):
    return float(np.asarray(sets, dtype=bool).sum(axis=1).mean())
