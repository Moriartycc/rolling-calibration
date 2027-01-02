"""Run both segmentation tasks for one image order."""

import json
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from design import GATE, TASKS, data, metricpath, record, sha, verify_layout
from measure import measure
from predict import infer, model_load


def configure():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)


def worker(idx, stage):
    start = time.monotonic()
    assert stage in ("validate", "full") and (idx in GATE) == (stage == "validate")
    stamp = Path(f"jobs/{idx:03d}.json")
    if stamp.is_file():
        r = json.loads(stamp.read_text())
        assert r["idx"] == idx and r["manifest"] == sha("run.sha256")
        for k in range(2):
            assert r["tasks"][k]["sha256"] == sha(metricpath(idx, k))
        print("already verified", idx)
        return
    if stage == "full":
        gate = json.loads(Path("jobs/release.json").read_text())
        assert (
            gate["passed"] and gate["validated"] == list(GATE) and gate["manifest"] == sha("run.sha256")
        )
    assert torch.cuda.is_available()
    configure()
    ds, n, b, order, marks, x, y = data(idx)
    assert np.array_equal(order, verify_layout(idx))
    model, noise = model_load("cuda")
    x = torch.as_tensor(x[:, None], device="cuda")
    print("running", idx, stage, torch.cuda.get_device_name(0), torch.__version__, n, b, flush=True)
    rows = []
    for k in range(2):
        tic = time.monotonic()
        # Holdout annotations stay on the CPU for evaluation only.
        train = torch.as_tensor(y[:n, k, None], device="cuda", dtype=torch.float32)
        info = infer(idx, k, model, noise, x, train, order, n, b)
        info["inference_wall_s"] = time.monotonic() - tic
        info.update(measure(idx, k, n, b, order, marks, y[:, k], "cuda"))
        info["total_s"] = time.monotonic() - tic
        print("task complete", idx, TASKS[k], info, flush=True)
        rows.append(info)
    record(
        stamp,
        dict(
            idx=idx,
            dataset=ds,
            stage=stage,
            tasks=rows,
            seconds=time.monotonic() - start,
            peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
            device=torch.cuda.get_device_name(0),
            manifest=sha("run.sha256"),
        ),
    )
    print("order verified", idx, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(100), metavar="0..99")
    index = parser.parse_args().index
    worker(index, "validate" if index in GATE else "full")
