"""Coverage of complete masks, plus a separate geometric size diagnostic."""

import numpy as np
import torch
from design import (
    GATE,
    METHODS,
    TASKS,
    audit_steps,
    metricpath,
    probes,
    save,
    sha,
    split,
    targets,
)
from predict import readraw
from replay import accept, replay
from scipy.ndimage import distance_transform_edt

LEVELS = np.arange(10, 100, 5)


def distance(a, b):
    # row i,j of the output compares b[i,j] with the best of a[i,:].
    a = a.flatten(2).float()
    b = b.flatten(2).float()
    overlap = b @ a.transpose(1, 2)
    total = b.sum(2)[:, :, None] + a.sum(2)[:, None]
    return (1 - (2 * overlap.double() / total.clamp_min(1)).amax(-1)).cpu().numpy()


def direct_score(candidates, observed):
    num = (candidates & observed).sum((-2, -1))
    den = candidates.sum((-2, -1)) + observed.sum((-2, -1))
    return 1 - (2 * num / np.maximum(1, den)).max(-1)


def scores(idx, k, n, b, order, y, device):
    d = np.full((n, n + b), np.nan)
    tol = np.full((n, b + 1, 32), np.nan)
    cache = np.empty((n, b, 8, 128, 16), np.uint8)
    truth = torch.as_tensor(y, device=device)
    for s in range(1, n + 1):
        base, ex, _, _ = readraw(idx, k, s, n, b, order)
        a = torch.as_tensor(base, device=device)
        d[s - 1, s:] = distance(a, truth[s:, None])[:, 0]
        q = targets(s, n, b)
        t = distance(a[q - s], torch.as_tensor(ex, device=device))
        tol[s - 1, -len(q) :] = np.sort(t, axis=1)
        cache[s - 1] = np.packbits(base[-b:], axis=-1)
        if idx in GATE and s in audit_steps(n):
            np.testing.assert_allclose(
                d[s - 1, s:], direct_score(base, y[s:, None]), rtol=0, atol=1.0e-14
            )
            for j in (0, -1):
                check = direct_score(base[q[j] - s][None], ex[j, :, None])
                np.testing.assert_allclose(check, t[j], rtol=0, atol=1.0e-14)
    assert np.isfinite(d).sum() == n * b + n * (n - 1) // 2
    assert np.isfinite(tol).sum() == (n * b + n - 1) * 32
    return d, tol, cache


def offsets(seed):
    # At -r, retain positions farther than r from background. At +r, retain
    # positions within r of foreground. Distance to outside is included.
    if not seed.any():
        return np.zeros((17, 128, 128), bool)
    a = distance_transform_edt(np.pad(seed, 1))[1:-1, 1:-1]
    b = distance_transform_edt(~seed)
    r = np.arange(1, 9)[:, None, None]
    return np.concatenate([a > r[::-1], seed[None], b <= r])


def candidates(refs, s):
    model_ids = sorted(set((s, *split(s))))
    seeds = refs[np.array(model_ids) - 1].reshape(-1, 128, 128)
    masks = np.concatenate([offsets(seed) for seed in seeds])
    np.testing.assert_array_equal(masks[8::17], seeds)
    return masks


def costs(refs, masks, device):
    a = torch.as_tensor(refs, device=device).float().flatten(2)
    b = torch.as_tensor(masks, device=device).float().flatten(1)
    overlap = (b @ a.flatten(0, 1).T).reshape(len(b), len(a), 8)
    den = b.sum(1)[:, None, None] + a.sum(2)[None]
    return (1 - (2 * overlap.double() / den.clamp_min(1)).amax(2)).T.cpu().numpy()


def original_geometry(idx, k, n, b, cache, d, tol, marks, states, device):
    size = np.zeros((len(audit_steps(n)), len(METHODS), b))
    counts = []
    for z, s in enumerate(audit_steps(n)):
        for j in range(b):
            refs = np.unpackbits(cache[:s, j], axis=-1).view(bool)
            family = candidates(refs, s)
            x = costs(refs, family, device)
            threshold = tol[s - 1, -b + j, 25]
            pr = accept(d, marks, s, x, threshold, 80, int(states[s - 1]))
            size[z, :, j] = pr.mean(axis=1)
            if j == 0:
                counts.append(len(family))
            if idx in GATE and j == 0:
                for i in (0, len(family) // 2, -1):
                    np.testing.assert_allclose(
                        x[:, i], direct_score(refs, family[i]), atol=1e-14, rtol=0
                    )
            if idx == 0 and s == n and j < 3:
                # Independent comparison layer is added later, during plotting.
                save(f"metrics/visual-{idx}-{k}-{j}.npz", masks=np.packbits(family, axis=-1), prob=pr)
        print("size", idx, TASKS[k], s, "of", n, "mean", size[z].mean(1).round(4), flush=True)
    return size, counts


def extremes(n, states):
    flags = np.zeros((n, len(METHODS)), np.int8)
    for s in range(1, n + 1):
        m = min(s - 1, 100)
        flags[s - 1, 1] = int(4 * (m + 1) > 5 * m)
        r = ((20000 - int(states[s - 1])) * m + 19999) // 20000
        flags[s - 1, 2] = 1 if m == 0 or r > m else -1 if r < 1 else 0
        for c, k in enumerate(split(s), 3):
            flags[s - 1, c] = int(4 * (s - k + 1) > 5 * (s - k))
    return flags


def measure(idx, k, n, b, order, marks, y, device):
    d, tol, cache = scores(idx, k, n, b, order, y, device)
    panel, live, states, prob = replay(d, tol, marks, 80, True)
    # Check the rolling and ACI histories independently of all panel outcomes.
    if idx in GATE:
        altered = d.copy()
        altered[:, n:] = 1.0
        _, live2, st2, _ = replay(altered, tol, marks)
        assert np.array_equal(live, live2) and np.array_equal(states, st2)
    curves = np.stack([replay(d, tol, marks, int(p))[0][-1] for p in LEVELS])
    np.testing.assert_array_equal(curves[list(LEVELS).index(80)], panel[-1])
    from sizes import full_size

    size, counts = full_size(cache, d, tol, marks, states, device)
    geometry_checks = 0
    if idx in GATE:
        oracle, oc = original_geometry(idx, k, n, b, cache, d, tol, marks, states, device)
        ps = np.array(audit_steps(n)) - 1
        np.testing.assert_array_equal(counts[ps], oc)
        np.testing.assert_allclose(size[ps], oracle, atol=1.0e-13, rtol=0)
        geometry_checks = b * len(ps)
    assert size.shape == (n, 7, b) and np.isfinite(size).all()
    flags = extremes(n, states)
    assert np.all(size[flags == 1] == 1) and np.all(size[flags == -1] == 0)
    assert np.all(panel[flags == 1] == 1) and np.all(panel[flags == -1] == 0)
    assert np.all((size >= 0) & (size <= 1))
    dest = metricpath(idx, k)
    save(
        dest,
        idx=idx,
        k=k,
        order=order,
        marks=marks,
        methods=METHODS,
        feedback=n - 1,
        panel=panel,
        live=live,
        states=states,
        prob=prob,
        levels=LEVELS,
        nominal=curves,
        probes=probes(n),
        size=size,
        counts=counts,
        flags=flags,
        d=d,
        tol=tol,
    )
    return dict(
        geometry_checks=geometry_checks,
        sha256=sha(dest),
        panel=panel[-1].tolist(),
        checkpoints=n,
        holdout=b,
        active_feedback=n - 1,
    )
