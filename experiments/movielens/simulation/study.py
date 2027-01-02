import numpy as np

GRID = np.arange(1, 11)
POOL = 300
PERM_SEED = 2026120933
MARK_SEED = 2026120934


def order_marks(viewer, rep):
    order = np.random.default_rng([PERM_SEED, viewer, rep]).permutation(POOL)
    marks = np.random.default_rng([MARK_SEED, viewer, rep]).random(POOL)[order]
    assert len(np.unique(marks)) == POOL and np.all((marks > 0) & (marks < 1))
    return order, marks


def score_grid(pred):
    a = pred.astype(np.int32)
    d = GRID.astype(np.int32) - a[..., 1, None]
    w = np.maximum(
        1, 2 * np.where(d < 0, a[..., 1, None] - a[..., 0, None], a[..., 2, None] - a[..., 1, None])
    )
    assert np.all(5040 % w == 0)
    return 2 * np.abs(d) * (5040 // w)
