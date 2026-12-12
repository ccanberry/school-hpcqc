"""Statistics for the thesis analysis (spec 12): paired Wilcoxon, Holm, bootstrap intervals, Spearman.

The statistical unit is the instance; arms with seeds are reduced to the median over seeds first (done by callers).
"""

import math

import numpy as np
from scipy import stats as st


def wilcoxon(a, b):
    """Two-sided paired Wilcoxon signed-rank test on a - b; zero differences dropped (Wilcoxon's convention).
    Exact p for n <= 25 without ties (scipy 'auto'). Returns (p, n_nonzero); p = 1 if every difference is 0."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    nz = d[d != 0]
    if len(nz) == 0:
        return 1.0, 0
    try:
        p = float(st.wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        p = 1.0
    return p, int(len(nz))


def holm(pvals):
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def boot_median_diff(a, b, n_boot=10000, seed=0, ci=0.95):
    """Median of paired differences a - b with a percentile bootstrap interval over instances."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    meds = np.median(d[idx], axis=1)
    lo, hi = np.percentile(meds, [100 * (1 - ci) / 2, 100 * (1 + ci) / 2])
    return float(np.median(d)), float(lo), float(hi)


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return math.nan, math.nan
    r = st.spearmanr(x[ok], y[ok])
    return float(r.statistic), float(r.pvalue)


def med_iqr(x):
    x = np.asarray([v for v in x if v is not None], float)
    if len(x) == 0:
        return math.nan, math.nan, math.nan
    return float(np.median(x)), float(np.percentile(x, 25)), float(np.percentile(x, 75))
