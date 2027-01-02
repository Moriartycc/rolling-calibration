"""Same-model historical votes, split scores, and continuous ACI from rating 21."""

import numpy as np
from design_ml import needed, split
from study import GRID, score_grid

NAMES = ["Native", "Rolling calibration", "ACI", "Split frozen at 20", "Split 20%", "Split 50%"]


def qprob(x, v, marks, rank):
    if rank > len(v):
        return np.ones(x.shape)
    if rank < 1:
        return np.zeros(x.shape)
    j = np.lexsort((marks, v))[rank - 1]
    return (x < v[j]) + (x == v[j]) * marks[j]


def evaluate(p, y, u, h):
    end = len(p)
    n = end - 20
    assert end in (200, 220) and y.shape == u.shape == (end + 100,)
    assert (p[needed(end)] >= 1).all()
    s = score_grid(p)
    rows = np.arange(20, end)
    checkpoints = (rows // h) * h
    diagonal = s[checkpoints, rows, y[rows] - 1]
    state = np.zeros(n + 1, dtype=np.int32)
    state[0] = 200
    fixed = np.zeros((n, 6, 2))
    live = np.zeros_like(fixed)
    targets = np.r_[0, np.arange(end, end + 100)]
    for step, i in enumerate(rows):
        targets[0] = i
        cur = checkpoints[step]
        start = max(0, step - 100)
        w = slice(start, step)
        past = diagonal[w]
        marks = u[20 + start : i]
        m = len(past)
        prob = np.zeros((6, 101, 10), float)
        current = p[cur, targets]
        prob[0] = (current[:, 0, None] <= GRID) & (GRID <= current[:, 2, None])
        if m < 4:
            prob[1] = 1
        else:
            # A vote becomes adverse when the candidate mark exceeds a crossing.
            old = s[checkpoints[w, None], targets[None, :]]
            mask = old > past[:, None, None]
            equal = old == past[:, None, None]
            below = mask.sum(0)
            rank = (4 * (m + 1) + 4) // 5
            prob[1] = below < rank
            a, b = np.where((below < rank) & (below + equal.sum(0) >= rank))
            if len(a):
                idx = np.argsort(marks)
                rank_on_ties = rank - below[a, b]
                cum = np.cumsum(equal[:, a, b][idx], axis=0, dtype=np.int16)
                pos = (cum >= rank_on_ties).argmax(0)
                prob[1, a, b] = marks[idx[pos]]
        alpha = int(state[step])
        prob[2] = qprob(s[cur, targets], past, marks, ((1000 - alpha) * m + 999) // 1000) if m else 1.0
        for col, k in enumerate((20, split(i, h, 20), split(i, h, 50)), 3):
            obs = s[k, np.arange(k, i), y[k:i] - 1]
            prob[col] = qprob(s[k, targets], obs, u[k:i], (4 * (len(obs) + 1) + 4) // 5)
        fixed[step, :, 0] = prob[:, np.arange(1, 101), y[end:] - 1].mean(axis=1)
        fixed[step, :, 1] = prob[:, 1:].sum(axis=(1, 2)) / 100
        selected = u[i] < prob[:, 0]
        live[step, :, 0] = selected[:, y[i] - 1]
        live[step, :, 1] = selected.sum(1)
        state[step + 1] = alpha + (1 if live[step, 2, 0] else -4)
    assert (
        (fixed >= 0).all()
        and (fixed[..., 0] <= 1 + 1e-12).all()
        and (fixed[..., 1] <= 10 + 1e-12).all()
    )
    return fixed, live, state


def audit(p, y, u, h, fixed, live, state):
    """Separate direct rank calculation for every incoming rating and selected full panels."""

    def direct(triple):
        d = GRID - triple[..., 1, None]
        width = np.where(
            d < 0,
            triple[..., 1, None] - triple[..., 0, None],
            triple[..., 2, None] - triple[..., 1, None],
        )
        return np.abs(d) / np.maximum(0.5, width)

    def crossing(a, z, marks, k):
        if k > len(z):
            return np.ones(a.shape[1:])
        if k < 1:
            return np.zeros(a.shape[1:])
        g = np.where(
            a > z[:, None, None], 0.0, np.where(a < z[:, None, None], 1.0, marks[:, None, None])
        )
        return np.partition(g, k - 1, axis=0)[k - 1]

    end = len(p)
    level = 200
    sc = direct(p)
    for t in range(20, end):
        j = t - 20
        assert state[j] == level
        b = t - t % h
        full = j in (
            0,
            1,
            3,
            4,
            9,
            10,
            11,
            19,
            20,
            39,
            40,
            79,
            98,
            99,
            100,
            101,
            119,
            125,
            130,
            150,
            179,
            180,
            181,
            199,
        )
        ix = np.r_[t, end : end + 100] if full else np.array([t])
        hist = np.arange(max(20, t - 100), t)
        keys = hist - hist % h
        past = sc[keys, hist, y[hist] - 1]
        m = len(hist)
        vals = [(p[b, ix, 0, None] <= GRID) & (GRID <= p[b, ix, 2, None])]
        k = int(np.ceil(0.8 * (m + 1)))
        vals.append(crossing(sc[keys[:, None], ix], past, u[hist], k))
        k = ((1000 - level) * m + 999) // 1000 if m else 1
        vals.append(crossing(np.broadcast_to(sc[b, ix], (m, len(ix), 10)), past, u[hist], k))
        for fit in [20, max(20, 4 * b // 5), max(20, b // 2)]:
            x = np.arange(fit, t)
            obs = sc[fit, x, y[x] - 1]
            vals.append(
                crossing(
                    np.broadcast_to(sc[fit, ix], (len(x), len(ix), 10)),
                    obs,
                    u[x],
                    int(np.ceil(0.8 * (len(x) + 1))),
                )
            )
        allp = np.stack(vals)
        bands = allp[:, 0] > u[t]
        np.testing.assert_array_equal(live[j], np.c_[bands[:, y[t] - 1], bands.sum(1)])
        if full:
            fp = allp[:, 1:]
            expected = np.c_[fp[:, np.arange(100), y[end:] - 1].mean(1), fp.sum(2).mean(1)]
            np.testing.assert_allclose(fixed[j], expected, atol=1e-12, rtol=0)
        level += 1 if bands[2, y[t] - 1] else -4
    assert level == state[-1]
