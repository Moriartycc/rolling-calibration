"""Reconstruct the example boundaries from the first paired order, nucleus task."""

import re
from pathlib import Path

import numpy as np
from PIL import Image
from replay import accept, direct

root = Path(".")
with np.load("metrics/000-0.npz") as z:
    order = z["order"]
    assert np.array_equal(order, np.random.default_rng([2026122305, 0]).permutation(900)[:600])
    info = dict(
        order=order,
        marks=z["marks"],
        d=z["d"],
        tol=z["tol"][-1, -100:, 25],
        prob=z["prob"][-1],
        size=z["size"][-1],
        counts=z["counts"][-1],
        state=z["states"][-1],
    )
steps = sorted(set([1, 16, 250] + list(range(400, 501))))
refs = []
for j in steps:
    with np.load("raw/000/0-%03d.npz" % j, allow_pickle=False) as f:
        assert int(f["idx"]) == 0 and int(f["k"]) == 0 and int(f["s"]) == j
        assert np.array_equal(f["support"], order[max(j - 16, 0) : j]) and np.array_equal(
            f["ids"], order[j:]
        )
        refs.append(f["base"][-100:])
        if j == 500:
            info["extra"] = f["extra"]
z = dict(info, steps=np.array(steps), refs=np.stack(refs))
p = np.load("rb-pool.npz")
order = z["order"]
ids = order[500:]
keys = p["keys"][ids]
classes = p["classes"][ids]
gray = p["x"][ids].astype(float)
gray -= gray.min((1, 2), keepdims=True)
gray /= gray.max((1, 2), keepdims=True)
gt = p["m"][ids] == 100
d = z["d"]
marks = z["marks"]
steps = z["steps"]
raw = z["refs"]
extra = z["extra"]
threshold = z["tol"]
pred = z["prob"]
states = int(z["state"])
old = d[np.arange(399, 499), np.arange(400, 500)]
votes = (d[399:499, 500:] < old[:, None]).sum(0)
ties = (d[399:499, 500:] == old[:, None]).sum(0)
assert np.array_equal((votes[ties == 0] >= 20), pred[1, ties == 0])
assert np.array_equal(pred, accept(d, marks, 500, d[:, 500:], threshold, 80, states))
assert np.array_equal(pred, direct(d, marks, 500, d[:, 500:], threshold, 80, states))


def score(p, t):
    return 1.0 - (
        2 * (p & t).sum(axis=(-2, -1)) / np.maximum(1, p.sum(axis=(-2, -1)) + t.sum(axis=(-2, -1)))
    ).max(-1)


def dist2(a):
    # distance to nearest true pixel, exact up to squared radius 64
    d = np.where(a, 0, 1000).astype(np.int16)
    for ax in [1, 2]:
        prev = d.copy()
        for off in range(1, 9):
            for signed in [off, -off]:
                q = np.roll(prev, signed, axis=ax)
                if ax == 1:
                    if signed > 0:
                        q[:, :signed, :] = 1000
                    else:
                        q[:, signed:, :] = 1000
                elif signed > 0:
                    q[:, :, :signed] = 1000
                else:
                    q[:, :, signed:] = 1000
                d = np.minimum(d, q + off * off)
    return d


def family(seeds):
    q = np.pad(seeds, ((0, 0), (1, 1), (1, 1)))
    a = dist2(~q)[:, 1:-1, 1:-1]
    b = dist2(q)[:, 1:-1, 1:-1]
    r = (np.arange(1, 9) ** 2)[None, :, None, None]
    masks = np.concatenate([a[:, None] > r[:, ::-1], seeds[:, None], b[:, None] <= r], axis=1)
    assert not (masks[:, :-1] & ~masks[:, 1:]).any()
    assert masks.shape == (40, 17, 128, 128)
    return masks


files = {p.stem: p for g in ["Train", "Test"] for p in (root / (g + "_bmp")).glob("*.bmp")}


def compute(j):
    assert ties[j] == 0 and np.isin(pred[:2, j], [0, 1]).all()
    im = Image.open(files[keys[j]])
    assert np.array_equal(
        np.array(im.convert("L").resize((128, 128), Image.Resampling.BILINEAR)), p["x"][ids[j]]
    )
    rgb = np.array(im.convert("RGB"))
    refs = np.unpackbits(raw[:, j], axis=-1).astype(bool)
    np.testing.assert_allclose(score(refs, gt[j]), d[steps - 1, j + 500], atol=1e-15, rtol=0)
    test = np.unpackbits(extra[j], axis=-1).astype(bool)
    np.testing.assert_allclose(
        np.sort(score(refs[-1:], test[:, None]))[25], threshold[j], atol=1e-15, rtol=0
    )
    masks = family(refs[np.searchsorted(steps, [1, 16, 250, 400, 500])].reshape(-1, 128, 128))
    assert masks.shape[0] * masks.shape[1] == z["counts"] == 680
    rr, cc = np.where(masks[:, -1].any(0) | refs.any((0, 1)))
    r = slice(rr.min(), rr.max() + 1)
    c = slice(cc.min(), cc.max() + 1)
    f = (
        refs[:, :, r, c]
        .reshape(-1, refs.shape[1] * (rr.max() - rr.min() + 1) * (cc.max() - cc.min() + 1))
        .reshape(len(steps) * 8, -1)
        .astype(np.float32)
    )
    t = masks[:, :, r, c].reshape(680, -1).astype(np.float32)
    sc = (
        1
        - (2 * (t @ f.T).astype(float) / np.maximum(1, t.sum(1)[:, None] + f.sum(1)[None, :]))
        .reshape(680, len(steps), 8)
        .max(-1)
    ).T
    for q in [1, 8, 18, 233, 679]:
        np.testing.assert_array_equal(sc[:, q], score(refs, masks.reshape(680, 128, 128)[q]))
    val = np.full((500, 680), np.nan)
    val[steps - 1] = sc
    pr = accept(d, marks, 500, val, threshold[j], 80, states)
    np.testing.assert_array_equal(pr, direct(d, marks, 500, val, threshold[j], 80, states))
    np.testing.assert_allclose(pr.mean(1), z["size"][:, j], atol=1e-13, rtol=0)
    pad = np.pad(masks, ((0, 0), (0, 0), (1, 1), (1, 1)))
    edge = (
        (masks != pad[:, :, 1:-1, 2:])
        | (masks != pad[:, :, 1:-1, :-2])
        | (masks != pad[:, :, 2:, 1:-1])
        | (masks != pad[:, :, :-2, 1:-1])
    )
    field = np.stack(
        [(v[:, :, None, None] * edge).max(axis=1).mean(0) for v in pr[:2].reshape(2, 40, 17)]
    )
    print(
        j,
        keys[j],
        classes[j],
        "model,RC:",
        pred[:2, j].astype(int),
        "votes:",
        votes[j],
        "accepted candidates:",
        pr[:2].sum(1).round(2),
        "corner",
        field[:, :22, -22:].max(),
        flush=True,
    )
    return (rgb, gray[j], gt[j], field, pred[:2, j], votes[j], keys[j], classes[j])


sel = sorted(list(range(6)), key=lambda i: tuple(map(int, re.split("[-_]", keys[i]))))
res = [compute(i) for i in sel]
np.savez_compressed(
    "boundaries.npz",
    ids=sel,
    keys=[a[6] for a in res],
    maps=[a[3] for a in res],
    hit=[a[4] for a in res],
)
