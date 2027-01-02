"""Exact set sizes at all checkpoints. Cache the comparisons used by the seven methods."""

import time

import numpy as np
import torch
import torch.nn.functional as F
from design import METHODS, split
from replay import accept


def disks():
    y, x = np.mgrid[-8:9, -8:9]
    masks = (x * x + y * y)[None] <= np.arange(1, 9)[:, None, None] ** 2
    w = torch.from_numpy(masks.astype(np.float32))[:, None].cuda()
    return w, w.sum((2, 3))[None, :, 0, None, None]


def families(seeds, w, counts):
    # Each disk sum counts foreground pixels. Padding is background for both operations.
    # Erosion retains pixels where the disk is full, dilation where the disk is nonempty.
    overlap = F.conv2d(seeds, w, padding=8).round_()
    erosion = (overlap == counts).flip(1)
    expansion = overlap > 0
    return torch.cat((erosion, seeds.bool(), expansion), 1)


def pairwise(ref, refsums, cur):
    n, _, _ = ref.shape
    f = cur.view(n, -1, 128 * 128).float()
    sums = f.sum(-1)
    overlaps = torch.bmm(f, ref.transpose(1, 2)).round_()
    denom = sums[:, :, None] + refsums[:, None, :]
    best = (
        (2 * overlaps.double() / denom.clamp_min_(1))
        .reshape(n, len(f[0]), ref.shape[1] // 8, 8)
        .amax(-1)
    )
    return (1.0 - best).transpose(1, 2).cpu().numpy()


@torch.inference_mode()
def full_size(cache, d, tol, marks, states, device):
    assert str(device) == "cuda"
    n, b = cache.shape[:2]
    assert b % 2 == 0 and cache.shape == (n, b, 8, 128, 16)
    w, counts = disks()
    start = time.monotonic()
    v = np.empty((n, len(METHODS), b))
    ids = [np.array(sorted(set([s, *split(s)]))) - 1 for s in range(1, n + 1)]
    refs = [
        np.array(sorted(set([*range(max(1, s - 100), s + 1), *split(s)]))) - 1 for s in range(1, n + 1)
    ]
    links = [set() for i in range(n)]
    for row, cols in zip(ids, refs):
        for j in row:
            links[j].update(cols)
    sizes = np.array([len(q) * 136 for q in ids])
    # Each set of candidate masks is generated once per prompt. Its scores are
    # kept for every earlier prompt that will be used in an eligible comparison.
    for block in range(0, b, 2):
        raw = np.unpackbits(cache[:, block : block + 2], axis=-1).transpose(1, 0, 2, 3, 4).copy()
        ref = torch.from_numpy(raw).cuda().reshape(2, n * 8, -1).float()
        sums = ref.sum(-1)
        banks = [[] for _ in range(n)]
        for k in range(0, n, 8):
            hi = min(k + 8, n)
            rids = np.array(sorted(set().union(*links[k:hi])))
            rix = torch.from_numpy((8 * rids[:, None] + np.arange(8)[None, :]).ravel()).cuda()
            fam = families(ref[:, 8 * k : 8 * hi].reshape(-1, 1, 128, 128), w, counts)
            val = pairwise(ref.index_select(1, rix), sums.index_select(1, rix), fam).reshape(
                2, len(rids), hi - k, 136
            )
            for j in range(k, hi):
                subset = np.array(sorted(links[j]))
                banks[j] = (subset, val[:, np.searchsorted(rids, subset), j - k].copy())
            del val, fam

        for i in range(2):
            for r, (f, rids) in enumerate(zip(ids, refs)):
                x = np.full((r + 1, 136 * len(f)), np.nan)
                for h, j in enumerate(f):
                    gids, y = banks[j]
                    m = np.searchsorted(gids, rids)
                    assert np.array_equal(gids[m], rids)
                    x[rids, h * 136 : (h + 1) * 136] = y[i, m]
                v[r, :, block + i] = accept(
                    d, marks, r + 1, x, tol[r, -b + block + i, 25], 80, int(states[r])
                ).mean(1)
        del banks, ref, sums
        if (block + 2) % 10 == 0 or block == 0:
            print(
                "geometry",
                block + 2,
                "of",
                b,
                "seconds",
                round(time.monotonic() - start, 2),
                flush=True,
            )
    return v, sizes
