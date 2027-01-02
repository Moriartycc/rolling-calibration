"""Predict and replay a single order, then combine the full study."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from design_ml import needed
from replay_ml import NAMES, audit, evaluate
from study import order_marks


def order_for(slot, repeat):
    order, marks = order_marks(slot, repeat)
    added = np.random.default_rng([2026121602, slot, repeat]).permutation(50)[:20]
    extra = np.random.default_rng([2026121603, slot, repeat]).random(50)[added]
    return (np.r_[order[:200], added + 300, order[200:]], np.r_[marks[:200], extra, marks[200:]])


def evaluate_order(pred, y, u):
    results = []
    for refresh in (1, 10):
        values = evaluate(pred, y, u, refresh)
        audit(pred, y, u, refresh, *values)
        results.append(values[0])
    return np.stack(results)


def infer(sample, slot, repeat):
    from agent import Agent

    viewer = sample["streams"][str(slot)]
    order, u = order_for(slot, repeat)
    y = np.array(viewer["ratings"], dtype=np.int16)[order]
    movies = [sample["movies"][str(viewer["movies"][j])] for j in order]
    model = Agent()
    pred = np.zeros((220, 320, 3), dtype=np.int8)
    request = needed(220)
    for k in range(20, 220):
        model.prefix(list(zip(movies[:k], y[:k])))
        targets = np.flatnonzero(request[k])
        for start in range(0, len(targets), 32):
            js = targets[start : start + 32]
            pred[k, js] = model.predict([movies[j] for j in js])
    fixed = evaluate_order(pred, y, u)
    out = Path("orders")
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / f"{slot}-{repeat}.npz", predictions=pred, fixed=fixed)


def encode(pred, y, u):
    # The two C++ analyses use the same compact, little-endian record.
    lut = np.zeros((11, 11, 11), np.uint8)
    for i, triple in enumerate(itertools.combinations_with_replacement(range(1, 11), 3), 1):
        lut[triple] = i
    codes = lut[tuple(np.moveaxis(pred[20:], -1, 0))]
    return (
        y.astype("u1").tobytes()
        + u[:220].astype("<f8").tobytes()
        + np.vstack([codes, codes[::10]]).tobytes()
    )


def combine(sample, slots):
    with np.load("external.npz") as features:
        sd, centers = features["sd"], features["centers"]
    new = iter(slots[195:])
    original = [i if i in slots else next(new) for i in range(250)]
    rng = np.random.default_rng(20261228)
    selected = [(original[i], j) for i, j in zip(rng.permutation(250)[:30], rng.integers(50, size=250))]
    paths = np.empty((30, 2, 200, 6, 2))
    means = np.zeros((2, 200, 6, 2))
    changes = np.zeros_like(means[:, 1:])
    below = np.zeros((2, 6), dtype=int)
    panel = []
    with open("inputs.bin", "wb") as data, open("features.bin", "wb") as features:
        for slot in slots:
            viewer = sample["streams"][str(slot)]
            collected = []
            for j in range(50):
                order, u = order_for(slot, j)
                y = np.array(viewer["ratings"], dtype=np.int16)[order]
                with np.load(f"orders/{slot}-{j}.npz") as result:
                    f = result["fixed"]
                    data.write(encode(result["predictions"], y, u))
                if (slot, j) in selected:
                    paths[selected.index((slot, j))] = f
                collected.append(f)
                ids = np.array(viewer["movies"])[order]
                features.write(np.asarray([sd[ids], centers[ids]], "<f8").tobytes())
                panel.append(ids[220:])
            v = np.stack(collected)
            means += v.sum(0)
            changes += np.abs(np.diff(v, axis=2)).sum(0)
            below += (v[..., 0] < 0.70).sum((0, 2))
    np.savez_compressed(
        "stats.npz",
        means=means / 12500,
        changes=changes / 12500,
        paths=paths,
        methods=NAMES,
        below=below,
    )
    films, idx, counts = np.unique(np.array(panel).ravel(), return_inverse=True, return_counts=True)
    idx.astype("<i4").tofile("title-index.bin")
    np.savez("titles.npz", sd=sd[films], appearances=counts)
    assert len(films) == 9597 and Path("inputs.bin").stat().st_size == 12500 * 72480


def summarize_local():
    with np.load("titles.npz") as q:
        sd, wt = q["sd"], q["appearances"]
    a = np.fromfile("movies.bin", dtype="<f8").reshape(13, -1)
    x = a[:, :-800].reshape(13, len(sd), 2, 2)
    m = x / wt[None, :, None, None] / 100
    groups = np.array([sd < 1, sd >= 1])
    b = a[:, -800:].reshape(13, 2, 2, 2, 100)
    ca = b / (groups @ wt)[None, :, None, None, None]
    for i, mask in enumerate(groups):
        np.testing.assert_allclose(ca[:, i].mean(-1), np.average(m[:, mask], axis=1, weights=wt[mask]))
    np.savez(
        "local.npz",
        sd=sd,
        wt=wt,
        V=m[:12, :, 0] * [100, 1],
        groups=ca[[0, 12], :, 0].transpose(0, 1, 3, 2) * [100, 1],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["predict", "combine", "local"])
    parser.add_argument("--index", type=int, choices=range(12500), metavar="0..12499", default=0)
    args = parser.parse_args()
    sample = json.loads(Path("sample.json").read_bytes())
    slots = sorted(map(int, sample["streams"]))
    if args.action == "predict":
        infer(sample, slots[args.index // 50], args.index % 50)
    elif args.action == "combine":
        combine(sample, slots)
    else:
        summarize_local()
