"""Verify all MovieLens aggregates against the 12,500 released histories."""

from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


def verify():
    # Match the viewer ordering used to sample the displayed trajectories.
    # The mapping refers to anonymous row positions in the released arrays.
    rows = np.loadtxt(DATA / "display-order.csv", dtype=int)
    np.testing.assert_array_equal(np.sort(rows), np.arange(250))
    rng = np.random.default_rng(20261228)
    viewers = rows[rng.permutation(250)[:30]]
    reps = rng.integers(50, size=250)[:30]
    paths = np.empty((30, 2, 200, 5, 2))
    means = np.zeros((2, 200, 5, 2))
    change = np.zeros((2, 199, 5, 2))
    below = np.zeros((2, 5), dtype=int)
    for start in range(0, 250, 25):
        file = DATA / "trajectories" / f"viewers-{start + 1:03d}-{start + 25:03d}.npz"
        with np.load(file) as z:
            arr = z["values"]
        assert arr.shape == (25, 50, 2, 200, 5, 2) and np.isfinite(arr).all()
        for i, values in enumerate(arr, start):
            means += values.sum(axis=0)
            change += np.abs(np.diff(values, axis=2)).sum(axis=0)
            below += (values[..., 0] < 0.70).sum(axis=(0, 2))
            for p in np.flatnonzero(viewers == i):
                paths[p] = values[reps[p]]
    # The small plotting cache still carries a frozen-split column (index 3)
    # from the original evaluation. Select the five methods reported in the paper.
    index = [0, 4, 5, 2, 1]
    with np.load(DATA / "stats.npz") as z:
        np.testing.assert_array_equal(below, np.take(z["below"], index, axis=-1))
        for x, key in [(paths, "paths"), (means / 12500, "means"), (change / 12500, "changes")]:
            np.testing.assert_allclose(x, np.take(z[key], index, axis=-2), rtol=0, atol=1e-12)
    print("Verified 12,500 MovieLens orders, both schedules and all 30 displayed paths.")


if __name__ == "__main__":
    verify()
