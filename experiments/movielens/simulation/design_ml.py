"""Row k uses exactly the first k ratings. Column j is movie number j+1."""

from functools import lru_cache

import numpy as np

H = (1, 10)
BETA = (20, 50)


def prefix(i, h):
    return 20 + (i - 20) // h * h


def split(i, h, pct):
    # Calendar time counts all ratings already observed, including the first 20.
    # When h=10 the same prompt is retained between refreshes. Calibration
    # incorporates new ratings each round, from the end of the training prefix.
    b = prefix(i, h)
    return max(20, b * (100 - pct) // 100)


@lru_cache(None)
def needed(end):
    keep = np.zeros((end, end + 100), bool)
    for i in range(20, end):
        keep[i, end:] = True
        for h in H:
            keep[prefix(i, h), i] = True
            for j in range(max(20, i - 100), i):
                k = prefix(j, h)
                keep[k, j] = keep[k, i] = True
            for pct in BETA:
                k = split(i, h, pct)
                keep[k, k : i + 1] = True
        keep[20, 20 : i + 1] = True
    return keep
