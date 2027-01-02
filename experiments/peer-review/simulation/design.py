"""Use the first ten selected human reviews as prompt warm-up."""

from functools import lru_cache

import numpy as np

INITIAL = 10
WINDOW = 100
N = 500
PANEL = 150
SPLITS = (20,)
METHODS = ["Native", "Rolling calibration", "ACI", "Split frozen at 10", "Split 20%"]


def split_prefix(i, pct):
    return max(INITIAL, ((100 - pct) * i) // 100)


def cuts(i):
    return (INITIAL, split_prefix(i, 20))


@lru_cache(None)
def missing():
    # The original job already predicts the diagonal and all held-out targets.
    want = np.zeros((N, N), bool)
    for i in range(INITIAL, N):
        want[max(INITIAL, i - WINDOW) : i, i] = True
        for k in cuts(i):
            want[k, k + 1 : i + 1] = True
    assert not np.tril(want).any() and not want[:INITIAL].any()
    return want


@lru_cache(None)
def plan():
    return tuple((int(k), np.flatnonzero(missing()[k])) for k in range(INITIAL, N - 1))


def preflight():
    mask = missing() | np.eye(N, dtype=bool)
    assert np.all(np.diag(mask))
    for t in range(INITIAL, N):
        assert mask[max(10, t - 100) : t, t].all()
        for k in (10, max(10, (4 * t) // 5)):
            assert mask[k, k : t + 1].all()
    assert all(len(js) > 0 and (js > k).all() for k, js in plan())
    assert sum(len(js) for k, js in plan()) == missing().sum() == 44339
    assert max(t - split_prefix(t, 20) for t in range(INITIAL, N)) == WINDOW
    print(
        "Extra queries per task",
        int(missing().sum()),
        "four tasks",
        int(missing().sum()) * 4,
        "number of prefixes per task",
        len(plan()),
        "16-query batches (minimum)",
        sum((len(js) + 15) // 16 for k, js in plan()),
    )


if __name__ == "__main__":
    preflight()
