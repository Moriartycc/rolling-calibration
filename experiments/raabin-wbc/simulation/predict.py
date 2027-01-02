"""Batch Tyche-TS on future images only. Supports never include a target mask."""

import time

import numpy as np
import torch
from design import (
    GATE,
    NOISE,
    ROOT,
    TASKS,
    WEIGHT_HASH,
    rawpath,
    save,
    sha,
    support,
    targets,
)
from tyche import tychets

BATCH = 8


def model_load(device):
    p = ROOT / "tyche_v1_model_weights_CVPR.pt"
    assert sha(p) == WEIGHT_HASH
    model = tychets(pretrained=False)
    model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model"], strict=True)
    model = model.eval().requires_grad_(False).to(device)
    noise = torch.cat(
        [
            torch.randn((1, 8, 1, 128, 128), generator=torch.Generator().manual_seed(seed))
            for seed in NOISE
        ]
    ).to(device)
    return model, noise


def forward(model, noise, context, images, banks):
    x, y = context
    assert 1 <= len(x) == len(y) <= 16
    q = len(images)
    z = model(
        x[None].expand(q, -1, -1, -1, -1),
        y[None].expand(q, -1, -1, -1, -1),
        images[:, None].expand(q, 8, -1, -1, -1),
        noise[banks],
    )
    assert z.shape == (q, 8, 1, 128, 128)
    return z[:, :, 0]


@torch.inference_mode()
def generate(model, noise, x, train_masks, order, n, b, s, audit=False):
    # train_masks is the just-revealed prefix. x includes unlabeled queries.
    assert len(train_masks) == s and s <= n
    hist = support(s)
    context = (x[max(s - 16, 0) : s], train_masks[max(s - 16, 0) : s])
    targets_now = targets(s, n, b)
    q0 = np.arange(s, n + b)
    queries = np.r_[q0, np.tile(targets_now, 4)]
    banks = np.r_[np.zeros(len(q0), int), np.repeat(np.arange(1, 5), len(targets_now))]
    assert set(order[hist]).isdisjoint(order[queries])
    pad = (-len(queries)) % BATCH
    qi = torch.as_tensor(np.pad(queries, (0, pad), mode="edge"), device=x.device)
    bi = torch.as_tensor(np.pad(banks, (0, pad), mode="edge"), device=x.device)
    tests = []
    rows = []
    finite = torch.ones((), device=x.device, dtype=torch.bool)
    for offset in range(0, len(qi), BATCH):
        a = qi[offset : offset + BATCH]
        c = bi[offset : offset + BATCH]
        z = forward(model, noise, context, x[a], c)
        finite.logical_and_(torch.isfinite(z).all())
        if audit and offset in (0, len(qi) - BATCH):
            # The official network is evaluated at fixed batch size. Audit a
            # permutation at this size as well as a smaller batch.
            perm = forward(model, noise, context, x[a.flip(0)], c.flip(0)).flip(0)
            small = forward(model, noise, context, x[a[:2]], c[:2])
            for mode, zref, new in [("reverse", z, perm), ("small", z[:2], small)]:
                diff = (new - zref).abs()
                frac = float(((new > 0) != (zref > 0)).float().mean())
                md = float(diff.max())
                assert torch.isfinite(new).all() and md < 0.005 and frac <= 1.0e-4, (mode, frac, md)
                tests.append((mode, frac, md))
        rows.append(z > 0)
    assert finite
    masks = torch.cat(rows)[: len(queries)].cpu().numpy()
    base = masks[: len(q0)]
    extra = (
        masks[len(q0) :]
        .reshape(4, len(targets_now), 8, 128, 128)
        .transpose(1, 0, 2, 3, 4)
        .reshape(len(targets_now), 32, 128, 128)
    )
    return base, extra, tests


def readraw(idx, k, s, n, b, order):
    with np.load(rawpath(idx, k, s)) as f:
        assert int(f["idx"]) == idx and int(f["k"]) == k and int(f["s"]) == s
        np.testing.assert_array_equal(f["support"], order[support(s)])
        np.testing.assert_array_equal(f["ids"], order[s:])
        np.testing.assert_array_equal(f["extra_ids"], order[targets(s, n, b)])
        base = np.unpackbits(f["base"], axis=-1).view(bool)
        extra = np.unpackbits(f["extra"], axis=-1).view(bool)
        assert base.shape == (n + b - s, 8, 128, 128) and extra.shape == (b + int(s < n), 32, 128, 128)
        return base, extra, float(f["elapsed"]), f["tests"].tolist()


def infer(idx, k, model, noise, x, y, order, n, b):
    checks = []
    elapsed = 0.0
    for s in range(1, n + 1):
        p = rawpath(idx, k, s)
        if p.is_file():
            _, _, sec, tests = readraw(idx, k, s, n, b, order)
        else:
            tic = time.monotonic()
            audit = idx in GATE and s in {1, 8, 16, n}
            base, extra, tests = generate(model, noise, x, y[:s], order, n, b, s, audit)
            sec = time.monotonic() - tic
            save(
                p,
                idx=idx,
                k=k,
                s=s,
                ids=order[s:],
                support=order[support(s)],
                extra_ids=order[targets(s, n, b)],
                base=np.packbits(base, axis=-1),
                extra=np.packbits(extra, axis=-1),
                elapsed=sec,
                tests=np.asarray(tests, dtype=str),
            )
        elapsed += sec
        checks += tests
        if s in (1, 8, 16, n) or s % 10 == 0:
            print("inference", idx, TASKS[k], s, n, "seconds", round(elapsed, 2), flush=True)
    if idx in GATE:
        assert len(checks) == 16
    return dict(
        seconds=elapsed,
        batch_checks=len(checks),
        max_pixel_change=max([float(v[1]) for v in checks], default=0.0),
        max_logit_change=max([float(v[2]) for v in checks], default=0.0),
    )
