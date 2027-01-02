"""Reconstruct the study from a licensed copy of ml-25m.zip in the working directory."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def priority(*keys):
    return hashlib.sha256("/".join(map(str, keys)).encode("ascii")).digest()


def prepare():
    archive = Path("ml-25m.zip")
    assert hashlib.md5(archive.read_bytes()).hexdigest() == "6b51fb2759a8657d3bfcbfc42b592ada"
    with zipfile.ZipFile(archive) as z:
        movies = pd.read_csv(z.open("ml-25m/movies.csv")).set_index("movieId")
        ratings = pd.read_csv(
            z.open("ml-25m/ratings.csv"),
            usecols=["userId", "movieId", "rating"],
            dtype={"userId": np.int32, "movieId": np.int32, "rating": np.float32},
        )
    sizes = ratings.groupby("userId").size()
    pilot = np.random.default_rng(2026120917).choice(
        sizes.index[sizes >= 200].to_numpy(), 120, replace=False
    )
    used = set(map(int, pilot))
    rows = {}

    def add(slot, uid, ids, lookup):
        rows[slot] = dict(movies=ids, ratings=[int(lookup[i] * 2) for i in ids])
        assert len(set(ids)) == len(ids) == 350

    # Two draws formed the initial cohort. Preserve each original slot for the
    # random order and tie-breaking seeds even when a viewer needs replacing.
    for start, seed, n in [(0, 2026120902, 200), (200, 2026121101, 50)]:
        eligible = sizes.index[(sizes >= 300) & ~sizes.index.isin(used)].to_numpy()
        rng = np.random.default_rng(seed)
        people = rng.choice(eligible, n, replace=False)
        used.update(map(int, people))
        groups = ratings[ratings.userId.isin(people)].groupby("userId")
        for slot, uid in enumerate(people, start):
            r = groups.get_group(uid)
            first = r.iloc[rng.choice(len(r), 300, replace=False)].movieId.tolist()
            lookup = r.set_index("movieId").rating.to_dict()
            if len(lookup) >= 350:
                more = sorted(
                    set(lookup).difference(first), key=lambda j: priority(2026121601, slot, j)
                )
                add(slot, uid, first + more[:50], lookup)
    assert len(rows) == 195
    eligible = sizes.index[(sizes >= 350) & ~sizes.index.isin(used)]
    new = sorted(eligible, key=lambda u: priority(2026121604, u))[:55]
    used.update(map(int, new))
    groups = ratings[ratings.userId.isin(new)].groupby("userId")
    for slot, uid in enumerate(new, 250):
        lookup = groups.get_group(uid).set_index("movieId").rating.to_dict()
        add(slot, uid, sorted(lookup, key=lambda j: priority(2026121605, slot, j))[:350], lookup)
    ids = sorted({j for row in rows.values() for j in row["movies"]})
    titles = {
        j: [str(movies.loc[j, "title"]), str(movies.loc[j, "genres"]).replace("|", ", ")] for j in ids
    }
    Path("sample.json").write_text(json.dumps(dict(streams=rows, movies=titles)), encoding="utf8")

    # External ratings determine the standard deviations. For the empirical CDF,
    # each eligible external viewer has equal total weight.
    count = np.bincount(ratings.userId, minlength=300000)
    outside = np.ones_like(count, bool)
    outside[list(used)] = False
    eligible = outside & (count >= 300)
    assert len(used) == 425 and eligible.sum() == 20027
    tally = np.zeros((3, 300000))
    weights = np.zeros(300000)
    for start in range(0, len(ratings), 400000):
        r = ratings.iloc[start : start + 400000]
        u, m = r.userId.to_numpy(), r.movieId.to_numpy()
        y = r.rating.to_numpy(dtype=float) * 2
        for dst, w in zip(tally, [None, y, y * y]):
            values = np.bincount(m[outside[u]], weights=None if w is None else w[outside[u]])
            dst[: len(values)] += values
        ok = eligible[u]
        values = np.bincount(m[ok], weights=1.0 / count[u[ok]])
        weights[: len(values)] += values
    n, s, squares = tally
    assert n.sum() == 24741464
    den = np.maximum(n, 1)
    sd = np.sqrt(np.maximum(0, squares / den / 4 - (s / den / 2) ** 2))
    sd[n < 10] = 1
    x, idx = np.unique(sd[weights > 0], return_inverse=True)
    mass = np.bincount(idx, weights=weights[weights > 0]) / eligible.sum()
    cdf = np.r_[0.0, mass.cumsum()]
    cdf[-1] = 1.0
    np.savez("external.npz", sd=sd, centers=cdf[np.searchsorted(x, sd, side="right")])
    print("Prepared 250 eligible viewers and the external reference distribution.")


if __name__ == "__main__":
    prepare()
