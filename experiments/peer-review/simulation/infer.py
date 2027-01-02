import json
import sys
import time
from pathlib import Path

import numpy as np
from design import N, missing, plan
from reviewer import ARMS, Judge, check_tokens, make_prompt, predict, torch

ROOT = Path(".")


def read(file):
    return json.loads(Path(file).read_bytes())


def read_feedback(r, i):
    k = r["feedback_rows"][i]
    return read(f"feedback/{k:03}.json")[r["feedback_review_indices"][i]]


def infer(t):
    assert 0 <= t < 200 and torch.cuda.is_available()
    r = read("proposed_splits.json")["runs"][t // 2]
    arm = ARMS[t % 2]
    memos = {
        k: read(f"memos/{arm}/{k:03}.json")["memo"] for k in r["feedback_rows"] + r["evaluation_rows"]
    }
    dest = ROOT / f"checkpoints/{t:03}"
    dest.mkdir(exist_ok=True, parents=True)
    VERSION = "review-v1"
    write_npz = np.savez_compressed
    path, panel = r["feedback_rows"], r["evaluation_rows"]
    torch.manual_seed(20261211)
    judge = Judge()
    check_tokens(judge)
    _, suffix = make_prompt(judge, [])
    queries = [judge.encode(memos[i] + suffix) for i in path]
    hold = [memos[i] for i in panel]
    extras = dict(plan())
    costs = np.array([11 + (1 + (len(extras[k]) + 15) // 16 if k in extras else 0) for k in range(N)])
    order1, order2 = missing().nonzero()
    base = np.empty((500, 151, 6), np.float32)
    add = np.empty((44339, 6), np.float32)
    secs = np.zeros(N)
    dev = np.zeros(N)
    history = []
    print("Starting", t, ARMS[t % 2], torch.cuda.get_device_name(0), flush=True)
    for i, row in enumerate(path):
        fn = dest / f"{i:03}.npz"
        js = extras.get(i, np.array([], int))
        start, stop = np.searchsorted(order1, [i, i + 1])
        assert len(js) == stop - start and np.array_equal(js, order2[start:stop])
        if not fn.exists():
            then = time.monotonic()
            live, dup = judge.panel(history, [memos[row]] + hold, i in (0, 10))
            more = np.empty((0, 6), np.float32)
            if len(js):
                pref, end = make_prompt(judge, history)
                assert end == suffix and len(pref) + 1024 <= 32768
                probe = i in (10, 12, 100, 249, 399, 498)
                which = ([i] if probe else []) + js.tolist()
                more = predict(judge, pref, [queries[j] for j in which], probe)
                if probe:
                    dup = max(dup, float(np.max(np.abs(more[0] - live[0]))))
                    more = more[1:]
            assert live.shape == (151, 6) and more.shape == (len(js), 6)
            write_npz(
                fn,
                version=VERSION,
                task=t,
                step=i,
                row=row,
                hist=path[max(0, i - 10) : i],
                cols=js,
                base=live,
                extra=more,
                seconds=time.monotonic() - then,
                dev=dup,
            )
        with np.load(fn, allow_pickle=False) as z:
            assert (
                str(z["version"]) == VERSION
                and int(z["task"]) == t
                and int(z["step"]) == i
                and int(z["row"]) == row
            )
            assert np.array_equal(z["hist"], path[max(0, i - 10) : i]) and np.array_equal(z["cols"], js)
            assert z["base"].shape == (151, 6) and z["extra"].shape == (len(js), 6)
            base[i] = z["base"]
            add[start:stop] = z["extra"]
            secs[i] = float(z["seconds"])
            dev[i] = float(z["dev"])
        history = (history + [judge.feedback_text(memos[row], read_feedback(r, i))])[-10:]

    Path("verified").mkdir(exist_ok=True)
    np.savez_compressed(
        f"verified/{t:03}.npz",
        logits=base,
        extra=add,
        feedback=path,
        panel=panel,
        prefix=order1,
        target=order2,
    )


if __name__ == "__main__":
    infer(int(sys.argv[1]))
