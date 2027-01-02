"""Calibrate the six logits and measure coverage of independent human reviews."""

import re

import numpy as np
from design import INITIAL, METHODS, PANEL, WINDOW, N, cuts, missing


def softmax(raw, T=1.0):
    v = np.asarray(raw, dtype=np.float64)
    assert T > 0 and np.isfinite(T) and np.isfinite(v).all() and v.shape[-1] == 6
    p = np.exp((v - v.max(-1, keepdims=True)) / T)
    return p / p.sum(-1, keepdims=True)


def continuous_scores(q, priorities, counts):
    # Same cumulative probability BEFORE the candidate as in replay_full.
    # Unlike stored whole percentages, the label probabilities are positive.
    # Use a monotone representation of the upper half based on remaining
    # mass to avoid cancelling small tails. It fixes the native threshold 80.
    p = np.asarray(q, dtype=np.float64)
    assert np.all(p > 0) and np.isfinite(p).all()
    order = np.lexsort((np.broadcast_to(priorities, p.shape), -p), axis=-1)
    m = np.take_along_axis(p, order, axis=-1)
    head = np.zeros_like(m)
    head[..., 1:] = m[..., :-1].cumsum(-1)
    tail = m[..., ::-1].cumsum(-1)[..., ::-1]
    a = np.where(head <= 0.5, 100.0 * head, 80.0 + 30.0 / np.log(2.5) * np.log(0.2 / tail))
    return np.take_along_axis(a, np.argsort(order, axis=-1), axis=-1)


def score_table(base, extra, r):
    # Encode CDF scores as ranks preserving all equalities and strict comparisons.
    # The pilot calibrator tests score < 1 for native inclusion.
    pr = np.random.default_rng(r["category_priority_seed"]).random((1000, 6))
    path = r["feedback_rows"]
    priority = pr[np.column_stack((path, np.broadcast_to(r["evaluation_rows"], (N, PANEL))))]
    raw = continuous_scores(softmax(base, 1.0), priority, None)
    k, q = np.nonzero(missing())
    other = continuous_scores(softmax(extra, 1.0), pr[np.asarray(path)[q]], None)
    levels = np.unique(np.r_[raw.ravel(), other.ravel(), 80.0])

    def encode(x):
        return np.searchsorted(levels, x) - np.searchsorted(levels, 80.0) + 1

    table = np.full((N, N, 6), np.nan)
    table[k, q] = encode(other)
    scores = encode(raw)
    np.testing.assert_array_equal(scores < 1, raw < 80.0)
    table[np.arange(N), np.arange(N)] = scores[:, 0]
    return table, scores[:, 1:]


def rank_set(candidates, past, marks, rank):
    if rank > len(past):
        return np.ones_like(candidates)
    if rank <= 0:
        return np.zeros_like(candidates)
    index = np.lexsort((marks, past))[rank - 1]
    v = past[index]
    return (candidates < v) + (candidates == v) * marks[index]


def votes(cand, obs, u):
    rank = (4 * (len(obs) + 1) + 4) // 5
    if rank > len(obs):
        return np.ones(cand.shape[1:])
    # A tied score, including +inf, becomes adverse at the saved historical mark.
    v = obs[:, None, None]
    crossing = np.where(cand > v, 0.0, np.where(cand < v, 1.0, u[:, None, None]))
    return np.partition(crossing, rank - 1, axis=0)[rank - 1]


def calibrate(table, panel, y, marks):
    n = N - INITIAL
    assert y.shape == marks.shape == (N,) and len(set(marks)) == N
    sets = np.empty((n, len(METHODS), PANEL, 6))
    live = np.zeros((n, len(METHODS), 2), dtype=np.int8)
    alpha = np.empty(n + 1, dtype=np.int32)
    alpha[0] = 200
    diag = table[np.arange(N), np.arange(N), y]
    schedule = np.empty((n, 2), dtype=np.int32)
    for j, i in enumerate(range(INITIAL, N)):
        past = np.arange(max(INITIAL, i - WINDOW), i)
        m = len(past)
        # First column is the incoming paper, next 150 columns are fixed.
        pred = np.empty((len(METHODS), PANEL + 1, 6))

        def current(k):
            return np.concatenate([table[k, i, None, :], panel[k]], axis=0)

        val = current(i)
        pred[0] = val < 1
        cand = np.concatenate([table[past, i, None, :], panel[past]], axis=1)
        assert not np.isnan(cand).any()
        pred[1] = votes(cand, diag[past], marks[past])
        pred[2] = rank_set(
            val, diag[past], marks[past], ((1000 - int(alpha[j])) * m + 999) // 1000 if m else 1
        )
        schedule[j] = cuts(i)
        for col, k in enumerate(schedule[j], 3):
            region = np.arange(k, i)
            own = table[k, region, y[region]]
            assert not np.isnan(own).any() and not np.isnan(table[k, i]).any()
            pred[col] = rank_set(current(k), own, marks[region], (4 * (len(region) + 1) + 4) // 5)
        sets[j] = pred[:, 1:]
        realized = marks[i] < pred[:, 0]
        live[j, :, 0] = realized[:, y[i]]
        live[j, :, 1] = realized.sum(1)
        alpha[j + 1] = alpha[j] + (1 if live[j, 2, 0] else -4)
    assert np.isfinite(sets).all() and 0 <= sets.min() <= sets.max() <= 1
    assert np.all(sets[:4, 1] == 1) and np.all(sets[:4, 3:] == 1)
    return sets, live, alpha, schedule


def audit(table, panel, y, marks, sets, live, alpha, schedule):
    # Direct vote count and explicit tie order. All incoming scores are checked;
    # selected checkpoints additionally check every test label for every paper.
    level = 200
    for i in range(10, 500):
        j = i - 10
        assert level == alpha[j] and tuple(schedule[j]) == (10, max(10, 4 * i // 5))
        ix = np.arange(max(10, i - 100), i)
        panel_check = i in (
            10,
            11,
            13,
            14,
            15,
            16,
            19,
            20,
            21,
            50,
            99,
            100,
            109,
            110,
            111,
            199,
            249,
            250,
            399,
            498,
            499,
        )

        def q(k):
            return np.vstack([table[k, i], panel[k]]) if panel_check else table[k, i : i + 1]

        prob = [q(i) < 1]
        rc = np.ones_like(q(i))
        if len(ix):
            own = table[ix, ix, y[ix]]
            c = np.array([q(k) for k in ix])
            adverse = (c > own[:, None, None]).sum(0)
            tied = c == own[:, None, None]
            rank = (4 * (len(ix) + 1) + 4) // 5 - adverse
            rc[rank <= 0] = 0.0
            for a, b in zip(*np.where((rank > 0) & (rank <= tied.sum(0)))):
                tied_marks = sorted(marks[ix][tied[:, a, b]])
                rc[a, b] = tied_marks[rank[a, b] - 1]
        prob.append(rc)
        for k in [None, 10, max(10, 4 * i // 5)]:
            ids = ix if k is None else np.arange(k, i)
            xx = ids if k is None else k
            score = table[xx, ids, y[ids]]
            a = sorted(zip(score, marks[ids]))
            pos = (
                ((len(ids) * (1000 - level) + 999) // 1000 if len(ids) else 1)
                if k is None
                else int(np.ceil(0.8 * (len(ids) + 1)))
            )
            z = q(i if k is None else k)
            if pos > len(ids):
                p = np.ones_like(z)
            elif pos < 1:
                p = np.zeros_like(z)
            else:
                cut, mark = a[pos - 1]
                p = np.where(z < cut, 1.0, np.where(z == cut, mark, 0.0))
            prob.append(p)
        values = np.stack(prob)
        decisions = marks[i] < values[:, 0]
        np.testing.assert_array_equal(live[j], np.c_[decisions[:, y[i]], decisions.sum(1)])
        if panel_check:
            np.testing.assert_array_equal(sets[j], values[:, 1:])
        level += 1 if decisions[2, y[i]] else -4
    assert alpha[-1] == level


pattern = re.compile(
    r"\b(?:LLMs?|VLMs?|MLLMs?|large language models?|foundation models?|vision.language models?)\b",
    re.I,
)


def scores(logits, priority):
    v = logits.astype(np.float64)
    e = np.exp(v - v.max(axis=2, keepdims=True))
    p = e / e.sum(axis=2, keepdims=True)
    assert np.all(p > 0) and np.isfinite(p).all()
    order = np.lexsort((priority, -p), axis=-1)
    mass = np.take_along_axis(p, order, axis=-1)
    head = np.zeros_like(mass)
    head[..., 1:] = mass[..., :-1].cumsum(-1)
    tail = mass[..., ::-1].cumsum(-1)[..., ::-1]
    # The same increasing numerical representation of pre-entry mass as evaluate.py.
    value = np.where(head <= 0.5, 100 * head, 80.0 + 30.0 / np.log(2.5) * np.log(0.2 / tail))
    return np.take_along_axis(value, np.argsort(order, axis=-1), axis=-1)


def direct(x, s, u):
    # Independent check for every label on audited rounds. Subtract strict
    # adverse votes first and use only exact score ties to resolve membership.
    rank = (4 * (len(s) + 1) + 4) // 5
    strict = (x > s[:, None, None]).sum(0)
    tied = x == s[:, None, None]
    out = (strict < rank).astype(float)
    for i, j in np.argwhere((strict < rank) & (strict + tied.sum(0) >= rank)):
        out[i, j] = np.sort(u[tied[:, i, j]])[rank - strict[i, j] - 1]
    return out


def groups(run, logits, answers, flag, proportions, prior):
    seq = np.array(run["feedback_rows"])
    ids = np.array(run["evaluation_rows"])
    assert len(set(seq) | set(ids)) == 650
    y = np.array([answers[k][j] for k, j in zip(seq, run["feedback_review_indices"])])
    u = np.random.default_rng(run["mark_seed"]).random(500)
    assert np.unique(u).size == 500
    pri = np.random.default_rng(run["category_priority_seed"]).random((1000, 6))
    z = scores(logits, pri[np.column_stack((seq, np.broadcast_to(ids, (500, 150))))])
    obs = z[np.arange(500), 0, y]
    pred = z[:, 1:]
    # One common candidate mark for all historical comparisons. The adverse
    # indicator switches at 0, U_i or 1. Use integer ranks for fast partition.
    marks = np.r_[0.0, np.sort(u), 1.0]
    order = np.searchsorted(marks, u)
    crossing = np.ascontiguousarray(
        np.where(
            pred > obs[:, None, None], 0, np.where(pred < obs[:, None, None], 501, order[:, None, None])
        ).transpose(1, 2, 0),
        dtype=np.uint16,
    )
    g = flag[ids].astype(int)
    masks = [g == 1, g == 0]
    count = np.array([int(v.sum()) for v in masks])
    assert count.min() > 0 and count.sum() == 150
    bygroup = np.empty((490, 2, 2, 2))  # checkpoint, rule, group, metric
    hist = np.empty((490, 2), int)
    original = np.empty((490, 2))
    idx = np.arange(500)

    def prob(arr, m):
        rank = (4 * (m + 1) + 4) // 5
        if rank > m:
            return np.ones(arr.shape[:2])
        return marks[np.partition(arr, rank - 1, axis=-1)[:, :, rank - 1]]

    for i in range(10, 500):
        j = i - 10
        first = max(i - 100, 10)
        window = idx[first:i]
        pool = prob(crossing[:, :, first:i], len(window))
        audit = j in (0, 3, 4, 49, 98, 99, 100, 101, 137, 265, 372, 489)
        if audit:
            np.testing.assert_array_equal(direct(pred[window], obs[window], u[window]), pool)
        original[j] = [(pool * proportions[ids]).mean(0).sum(), pool.sum(-1).mean()]
        for k, mask in enumerate(masks):
            use = window[flag[seq[window]] == (k == 0)]
            hist[j, k] = len(use)
            seg = crossing[mask, :, first:i]
            take = seg[:, :, use - first]
            loc = prob(take, len(use))
            if audit:
                np.testing.assert_array_equal(direct(pred[use][:, mask], obs[use], u[use]), loc)
            for q, h in enumerate([pool[mask], loc]):
                bygroup[j, q, k] = [(h * proportions[ids[mask]]).sum(1).mean(), h.sum(1).mean()]
    np.testing.assert_array_equal(hist.sum(1), np.minimum(np.arange(490), 100))
    np.testing.assert_allclose(
        bygroup[:, 0].transpose(0, 2, 1) @ (count / 150), original, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(original, prior[:, 1], rtol=0, atol=1e-12)
    assert np.isfinite(bygroup).all()
    return bygroup, hist, count
