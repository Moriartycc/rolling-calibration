"""Verify paired metrics, replay ranks from scratch, and measure the run cost."""

import json
from pathlib import Path

import numpy as np
from design import (
    GATE,
    METHODS,
    layout,
    metricpath,
    probes,
    rawpath,
    record,
    sha,
    split,
    targets,
)
from replay import replay


def verify(i, strict):
    ds, n, b, order, marks = layout(i)
    stamp = json.loads(Path(f"jobs/{i:03d}.json").read_text())
    assert stamp["manifest"] == sha("run.sha256") and stamp["idx"] == i and stamp["dataset"] == ds
    assert len(stamp["tasks"]) == 2 and stamp["seconds"] > 0
    for k, row in enumerate(stamp["tasks"]):
        p = metricpath(i, k)
        assert row["sha256"] == sha(p)
        assert row["checkpoints"] == n and row["holdout"] == b and row["active_feedback"] == n - 1
        if strict:
            assert (
                row["batch_checks"] == 16
                and row["max_logit_change"] < 0.005
                and row["max_pixel_change"] <= 1e-4
            )
        with np.load(p) as f:
            assert int(f["idx"]) == i and int(f["k"]) == k
            assert np.array_equal(f["order"], order) and np.array_equal(f["marks"], marks)
            assert list(f["methods"]) == list(METHODS)
            assert np.array_equal(f["probes"], probes(n))
            assert np.array_equal(f["levels"], np.arange(10, 100, 5))
            assert f["panel"].shape == (n, 7) and f["live"].shape == (n - 1, 7)
            assert f["prob"].shape == (n, 7, b)
            assert f["nominal"].shape == (18, 7) and f["size"].shape == (len(probes(n)), 7, b)
            assert f["flags"].shape == (n, 7)
            assert (f["counts"] == [17 * 8 * len(set((s, *split(s)))) for s in probes(n)]).all()
            for tag in ("panel", "live", "prob", "nominal", "size"):
                data = f[tag]
                assert np.isfinite(data).all() and data.min() >= 0 and data.max() <= 1
            np.testing.assert_allclose(f["prob"].mean(-1), f["panel"])
            np.testing.assert_allclose(f["panel"][-1], f["nominal"][14])
            np.testing.assert_allclose(row["panel"], f["panel"][-1])
            assert (f["size"][f["flags"] == 1] == 1).all() and (f["size"][f["flags"] == -1] == 0).all()
            if strict:
                assert row["geometry_checks"] == 8 * b
                d = f["d"]
                tol = f["tol"]
                for s in range(1, n + 1):
                    assert np.isnan(d[s - 1, :s]).all() and np.isfinite(d[s - 1, s:]).all()
                    assert np.isfinite(tol[s - 1, -len(targets(s, n, b)) :]).all()
                    assert rawpath(i, k, s).stat().st_size > 0
                for tag, z in zip(("panel", "live", "states", "prob"), replay(d, tol, marks, 80, True)):
                    np.testing.assert_array_equal(z, f[tag])
                np.testing.assert_array_equal(
                    f["states"][1:] - f["states"][:-1], 20 - 100 * (1 - f["live"][:, 2])
                )
    return stamp


def gate():
    rows = [verify(i, True) for i in GATE]
    average = [float(np.mean([r["seconds"] for r in rows if r["dataset"] == ds])) for ds in (1,)]
    hours = 100 * sum(average) / 3600.0
    summary = dict(
        passed=True,
        validated=list(GATE),
        manifest=sha("run.sha256"),
        seconds_per_paired_order=average,
        projected_worker_GPU_hours=hours,
        with_20pct_buffer=1.2 * hours,
        devices=[r["device"] for r in rows],
    )
    print(json.dumps(summary, indent=2), flush=True)
    # Both full-length paired validations count toward the planned 100 trials.
    assert hours > 0
    record("jobs/release.json", summary)


if __name__ == "__main__":
    gate()
