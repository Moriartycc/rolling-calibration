"""Raabin-WBC. One image order per paired trial, 500 prompts and 100 fixed holdouts."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.getenv("TYCHE_ROOT", "."))
TASKS = ("nucleus", "cell")
METHODS = (
    "Tyche output",
    "Rolling calibration",
    "ACI",
    "Frozen 1",
    "Split 20%",
    "Split 50%",
    "Frozen 16",
)
GATE = (0, 1)
DATA_HASH = "74b7c7780aa59ee2970900e95cfd32ef0cb4a18759897f20b608726f11e075f8"
WEIGHT_HASH = "192144d3882ec6b16e8ef73143cfa2bb287c8d6723f0382aa5cd2a8689113380"
NOISE = [890026, 600567, 600568, 600569, 600570]
SEED = 2026122305


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, **data):
    p = Path(path)
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **data)
    tmp.replace(p)


def record(path, report):
    p = Path(path)
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".partial")
    tmp.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def layout(idx):
    assert 0 <= idx < 100
    n, b = 500, 100
    order = np.random.default_rng([SEED, idx]).permutation(900)[: n + b].copy()
    marks = np.random.default_rng([SEED, idx, 1]).random(n + b)
    return 1, n, b, order, marks


def data(idx):
    ds, n, b, order, marks = layout(idx)
    p = ROOT / "rb-pool.npz"
    assert sha(p) == DATA_HASH
    with np.load(p, allow_pickle=False) as f:
        assert len(set(f["fields"])) == len(set(f["keys"])) == 900
        x = f["x"][order].astype(np.float32)
        m = f["m"][order]
    assert x.shape == m.shape == (600, 128, 128) and np.array_equal(np.unique(m), [0, 100, 255])
    x -= x.min(axis=(1, 2), keepdims=True)
    peak = x.max(axis=(1, 2), keepdims=True)
    assert (peak > 0).all()
    x /= peak
    y = np.stack([m == 100, m != 0], axis=1)
    assert y.any((-2, -1)).all() and (m == 255).any((-2, -1)).all()
    return ds, n, b, order, marks, x, y


def split(s):
    return (1, max(1, 4 * s // 5), max(1, s // 2), min(s, 16))


def support(s):
    return np.arange(max(0, s - 16), s)


def targets(s, n, b):
    return np.r_[s : s + int(s < n), n : n + b]


def probes(n):
    return tuple(range(1, n + 1))


def audit_steps(n):
    return [1, 8, 16, 20, 50, 101, 250, n]


def rawpath(idx, k, s):
    return Path(f"raw/{idx:03d}/{k}-{s:03d}.npz")


def metricpath(idx, k):
    return Path(f"metrics/{idx:03d}-{k}.npz")


def verify_layout(idx):
    ds, n, b, order, marks = layout(idx)
    assert len(order) == len(set(order)) == n + b and len(np.unique(marks)) == n + b
    assert set(order[:n]).isdisjoint(order[n:]) and order.max() < 900
    for s in range(1, n + 1):
        q = targets(s, n, b)
        assert np.array_equal(q[-b:], np.arange(n, n + b))
        assert len(q) == b + (s < n) and np.all(q >= s)
        if s < n:
            assert q[0] == s
        for t in (s, *split(s)):
            assert 1 <= t <= s and max(support(t)) == t - 1
            assert len(support(t)) == min(16, t)
            assert t <= min(q)
    return order
