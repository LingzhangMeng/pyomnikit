"""omnikit.topo — 0-dimensional persistent homology, dependency-free.

Vietoris-Rips H0 of a point cloud is exactly the single-linkage MST: each finite
persistence bar is one MST edge (birth 0, death = edge length). This module
implements the H0 diagram, persistent entropy, and the bottleneck distance
between two H0 diagrams (common birth 0; a bar matched to the diagonal costs d/2).

For H1+ loops use `ripser` + `persim` (see the project PROVISIONING doc).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform


def h0_diagram(points):
    """H0 persistence (deaths = MST edge weights), descending. Exact, no deps beyond scipy."""
    points = np.asarray(points, dtype=float)
    D = squareform(pdist(points))
    mst = minimum_spanning_tree(D).toarray()
    w = mst[mst > 0]
    return np.sort(w)[::-1]


def persistent_entropy(deaths):
    """Shannon entropy of the normalised bar lengths."""
    d = np.asarray(deaths, dtype=float)
    d = d[d > 0]
    if d.size == 0:
        return 0.0
    p = d / d.sum()
    return float(-(p * np.log(p)).sum())


def bottleneck_h0(a, b):
    """Bottleneck distance between two H0 diagrams (common birth 0).

    Both diagrams are matched in descending order; each unmatched bar is matched
    to the diagonal at cost death/2. Exact for 1-D (H0) diagrams.
    """
    a = np.sort(np.asarray(a, dtype=float))[::-1]
    b = np.sort(np.asarray(b, dtype=float))[::-1]
    m = min(len(a), len(b))
    paired = float(np.max(np.abs(a[:m] - b[:m]))) if m else 0.0
    extra = 0.0
    if len(a) > m:
        extra = max(extra, float(a[m:].max()) / 2.0)
    if len(b) > m:
        extra = max(extra, float(b[m:].max()) / 2.0)
    return float(max(paired, extra))


def persistence_summary(points):
    """Convenience: {'deaths', 'entropy', 'n_bars'} for a point cloud."""
    d = h0_diagram(points)
    return {"deaths": d, "entropy": persistent_entropy(d), "n_bars": int(len(d))}
