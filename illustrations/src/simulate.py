"""A reproducible illustrative data stream and exact overlap geometry for Eq. (3).

All regressions at step i use only observations strictly before i.
Run plot.py from this folder to reproduce the paper figure.
"""

from fractions import Fraction
from itertools import combinations

import numpy as np

N = 9
ALPHA = Fraction(1, 5)
CUT = (1 - ALPHA) * (N + 1)
# q = minimum number of strict favorable comparisons, including tie ordering.
Q = N + 1 - int(np.ceil(float(CUT)))


def prior(x):
    return 0.84 * np.tanh(4.4 * (np.asarray(x) - 0.50))


def scale(x):
    return 0.30 + 0.17 * np.asarray(x)


def stream(seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, N + 1)
    eps = rng.standard_normal(N)
    # Only the ninth error is redrawn using an independent stream.
    # Choose a central score for the figure while preserving all other values.
    eps[-1] = np.random.default_rng(23).standard_normal()
    # Last X only. No test outcome is used or plotted.
    y = prior(x[:-1]) + scale(x[:-1]) * eps
    u = rng.uniform(0.0, 1.0, N + 1)
    return x, y, u


def fit(x, y):
    # Predict the standardized residual using the prior and a small ridge update.
    z = 2 * x[:-1] - 1.0
    d = np.column_stack([np.ones(N), z])
    e = (y - prior(x[:-1])) / scale(x[:-1])
    coefs = np.empty_like(d)
    for j in range(N):
        coefs[j] = np.linalg.solve(d[:j].T @ d[:j] + 3 * np.eye(2), d[:j].T @ e[:j])
    pred = prior(x[:-1]) + scale(x[:-1]) * (d * coefs).sum(1)
    s = np.abs(y - pred) / scale(x[:-1])
    return coefs, pred, s


def ends(x, coefs, scores):
    # Normalized lower and upper endpoint functions are affine in 2*x-1.
    x = np.asarray(x)[..., None]
    center = prior(x) + scale(x) * (coefs[:, 0] + (2 * x - 1) * coefs[:, 1])
    return center - scale(x) * scores, center + scale(x) * scores


def crossings(coefs, scores):
    # Between consecutive crossings the endpoint ordering is fixed. Hence
    # testing connectedness at every crossing and midpoint is exhaustive.
    a = np.r_[coefs[:, 0] - scores, coefs[:, 0] + scores]
    b = np.tile(coefs[:, 1], 2)
    pts = {0.0, 1.0}
    for i, j in combinations(range(2 * N), 2):
        if b[i] != b[j]:
            t = 0.5 * (1.0 + (a[j] - a[i]) / (b[i] - b[j]))
            if 0 < t < 1:
                pts.add(t)
    return np.array(sorted(pts))


def intervals(x, coefs, scores, u):
    """Return all components of the vertical section and endpoint inclusion flags."""
    lo, hi = ends(x, coefs, scores)
    tie_inside = u[-1] < u[:-1]
    out = []

    def keep(y):
        interior = (lo < y) & (y < hi)
        tied = (lo == y) | (hi == y)
        return np.count_nonzero(interior | (tied & tie_inside)) >= Q

    pts = np.unique(np.r_[lo, hi])
    for i, p in enumerate(pts):
        pin = keep(p)
        right = i < len(pts) - 1 and keep(0.5 * (p + pts[i + 1]))
        if not (pin or right):
            continue
        q = pts[i + 1] if right else p
        if out and out[-1][1] == p and pin:
            out[-1] = (out[-1][0], q, out[-1][2], keep(q))
        else:
            out.append((p, q, pin, keep(q)))
    return out


def geometry(x, y, u):
    coefs, pred, scores = fit(x, y)
    breaks = crossings(coefs, scores)
    # The drawing uses a connected example. Check that no gaps are filled.
    for x0 in np.r_[breaks, 0.5 * (breaks[1:] + breaks[:-1])]:
        a, b = ends(x0, coefs, scores)
        a, b = np.sort(a), np.sort(b)
        assert np.all(b[: N - Q] > a[Q:] + 1e-10)  # no dip below Q
    grid = np.unique(np.r_[np.linspace(0, 1, 1601), breaks, x])
    lower, upper = ends(grid, coefs, scores)
    bottom = np.sort(lower, axis=1)[:, Q - 1]
    top = np.sort(upper, axis=1)[:, -Q]
    assert np.all(bottom < top)
    sections = intervals(x[-1], coefs, scores, u)
    assert len(sections) == 1
    at_test = np.searchsorted(grid, x[-1])
    np.testing.assert_allclose(sections[0][:2], [bottom[at_test], top[at_test]])
    return coefs, pred, scores, grid, bottom, top, sections[0]
