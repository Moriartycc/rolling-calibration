"""Combine paired image orders. Average over the same 100 test images at each round."""

from pathlib import Path

import numpy as np
from design import METHODS, TASKS, layout


def aggregate(open_file):
    values = np.empty((100, 2, 500, 7, 2))
    counts = None
    for i in range(100):
        _, n, b, order, marks = layout(i)
        for task in range(2):
            with np.load(open_file(f"metrics/{i:03d}-{task}.npz")) as z:
                np.testing.assert_array_equal(z["order"], order)
                np.testing.assert_array_equal(z["marks"], marks)
                assert z["prob"].shape == z["size"].shape == (n, 7, b)
                np.testing.assert_array_equal(z["methods"], METHODS)
                if counts is None:
                    counts = z["counts"]
                np.testing.assert_array_equal(z["counts"], counts)
                np.testing.assert_allclose(z["prob"].mean(-1), z["panel"], rtol=0, atol=1e-12)
                values[i, task, :, :, 0] = z["panel"]
                values[i, task, :, :, 1] = z["size"].mean(-1)
    return values, counts


if __name__ == "__main__":
    results, counts = aggregate(Path)
    np.savez_compressed(
        "paired-holdout.npz",
        values=results,
        candidate_counts=counts,
        tasks=TASKS,
        rounds=np.arange(1, 501),
        methods=METHODS,
        metrics=["coverage", "size"],
        trials=np.arange(1, 101),
    )
