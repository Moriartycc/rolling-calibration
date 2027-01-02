"""Whole-mask calibration and independent rank checks. s counts observed labels."""

import numpy as np
from design import METHODS, split, targets


def cutoff(x, v, u, r):
    if r > len(v):
        return np.ones_like(x)
    if r <= 0:
        return np.zeros_like(x)
    j = np.lexsort((u, v))[r - 1]
    return (x < v[j]) + (x == v[j]) * u[j]


def accept(d, mk, s, x, threshold, p, state):
    # d[j-1,i] is the score of image i+1 under prompt j. Candidate scores x
    # are indexed by historical prompt (one row for each j through s).
    out = np.zeros((len(METHODS), x.shape[1]), float)
    out[0] = x[s - 1] <= threshold
    j = np.arange(max(1, s - 100), s)
    v = d[j - 1, j]
    rank = (p * (len(j) + 1) + 99) // 100
    if rank > len(j):
        out[1] = 1.0
    else:
        old = x[j - 1]
        crossing = np.where(old > v[:, None], 0.0, np.where(old < v[:, None], 1.0, mk[j, None]))
        out[1] = np.partition(crossing, rank - 1, axis=0)[rank - 1]
    r = ((20000 - state) * len(j) + 19999) // 20000
    out[2] = cutoff(x[s - 1], v, mk[j], r) if len(j) else 1.0
    for a, k in enumerate(split(s), 3):
        out[a] = cutoff(x[k - 1], d[k - 1, k:s], mk[k:s], (p * (s - k + 1) + 99) // 100)
    return out


def direct(d, mk, s, x, threshold, p, state):
    # Independent vote-count computation, integrating the same uniform test
    # mark over each possible interval between observed tie marks.
    def count(z, v, u, rank):
        if rank > len(v):
            return np.ones(z.shape[-1])
        if rank < 1:
            return np.zeros(z.shape[-1])
        bad = np.sum(z > v[:, None], axis=0)
        tied = z == v[:, None]
        r = (bad < rank).astype(float)
        for col in np.nonzero((bad < rank) & (bad + tied.sum(0) >= rank))[0]:
            r[col] = sorted(u[tied[:, col]])[rank - 1 - bad[col]]
        return r

    j = np.arange(max(1, s - 100), s)
    v = d[j - 1, j]
    m = len(j)

    def shared(s0, cal, m, rank):
        return count(np.broadcast_to(x[s0], (len(cal), x.shape[1])), cal, m, rank)

    result = [
        (x[-1] <= threshold).astype(float),
        count(x[j - 1], v, mk[j], int(np.ceil(p * (m + 1) / 100))),
        shared(-1, v, mk[j], int(np.ceil((20000 - state) * m / 20000))) if m else np.ones(x.shape[1]),
    ]
    for k in (1, max(1, 80 * s // 100), max(1, 50 * s // 100), min(s, 16)):
        result.append(shared(k - 1, d[k - 1, k:s], mk[k:s], int(np.ceil(p * (s - k + 1) / 100))))
    return np.array(result)


def replay(d, tol, mk, p=80, check=False):
    n = len(d)
    b = d.shape[1] - n
    assert tol.shape == (n, b + 1, 32) and mk.shape == (n + b,)
    panel = np.zeros((n, len(METHODS)))
    probs = np.zeros((n, len(METHODS), b))
    live = np.zeros((n - 1, len(METHODS)))
    states = np.zeros(n, int)
    states[0] = (100 - p) * 200
    col = (p * 32 + 99) // 100 - 1
    for s in range(1, n + 1):
        q = targets(s, n, b)
        x = d[:s, q]
        thresh = tol[s - 1, -len(q) :, col]
        a = accept(d, mk, s, x, thresh, p, int(states[s - 1]))
        if check:
            assert np.isfinite(x).all() and np.isfinite(thresh).all()
            np.testing.assert_array_equal(a, direct(d, mk, s, x, thresh, p, int(states[s - 1])))
        probs[s - 1] = a[:, -b:]
        panel[s - 1] = probs[s - 1].mean(1)
        if s < n:
            live[s - 1] = mk[s] < a[:, 0]
            states[s] = states[s - 1] + 100 - p - 100 * int(live[s - 1, 2] == 0)
    assert np.all((probs >= 0) & (probs <= 1))
    return panel, live, states, probs


def tests():
    for n, b in [(50, 50), (199, 100)]:
        rng = np.random.default_rng(243 + n)
        d = rng.integers(0, 6, size=(n, n + b)) / 5
        d[np.tri(*d.shape, dtype=bool)] = np.nan
        t = np.sort(rng.random((n, b + 1, 32)), axis=-1)
        u = rng.random(n + b)
        for p in [10, 50, 80, 95]:
            a, z, st, pr = replay(d, t, u, p, True)
            for s in range(1, n + 1):
                if s < n:
                    # Realized candidate tie marks give the live decisions.
                    j = np.arange(max(1, s - 100), s)
                    votes = (
                        (d[j - 1, s] > d[j - 1, j]) | ((d[j - 1, s] == d[j - 1, j]) & (u[s] > u[j]))
                    ).sum()
                    assert z[s - 1, 1] == (votes * 100 < p * (len(j) + 1))
                    for c, k in enumerate(split(s), 3):
                        v = d[k - 1, k:s]
                        bad = ((d[k - 1, s] > v) | ((d[k - 1, s] == v) & (u[s] > u[k:s]))).sum()
                        assert z[s - 1, c] == (100 * bad < p * (s - k + 1))
            assert np.array_equal(st[1:] - st[:-1], 100 - p - 100 * (1 - z[:, 2]))
            if p == 80:
                assert (a[:4, 1] == 1).all()
            e = d.copy()
            e[:, n:] = 0.0
            _, live2, state2, _ = replay(e, t, u, p)
            np.testing.assert_array_equal(live2, z)
            np.testing.assert_array_equal(state2, st)
        print("direct ranks, ties, rolling history, splits and panel isolation pass", n, b)


if __name__ == "__main__":
    tests()
