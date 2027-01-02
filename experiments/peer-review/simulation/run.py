"""Replay the two reviewer arms given the direct-logit forecast arrays."""

import json
from pathlib import Path

import numpy as np
from calibrate import audit, calibrate, groups, pattern, score_table


def inputs(papers, answers):
    flags = np.zeros(1000, dtype=bool)
    probs = np.zeros((1000, 6))
    for i, ys in answers.items():
        p = papers[str(i)]
        flags[i] = bool(pattern.search(p["title"] + " " + p["abstract"]))
        probs[i] = np.bincount(ys, minlength=6) / len(ys)
    assert flags.sum() == 442 and len(answers) == 844
    return flags, probs


def measure(r, base, extra, answers, flags, probs):
    y = np.array([answers[i][j] for i, j in zip(r["feedback_rows"], r["feedback_review_indices"])])
    u = np.random.default_rng(r["mark_seed"]).random(500)
    table, hold = score_table(base, extra, r)
    result = calibrate(table, hold, y, u)
    audit(table, hold, y, u, *result)
    # Average first across the reviews of a paper and then across the panel.
    sets = result[0]
    coverage = (sets * probs[r["evaluation_rows"]]).mean(-2).sum(-1)
    sizes = sets.sum(-1).mean(-1)
    values = np.stack((coverage, sizes), axis=-1)[:, [0, 1, 2, 4]]
    grouped, hist, counts = groups(r, base, answers, flags, probs, values)
    return values, grouped, hist, counts


def main():
    plan = json.loads(Path("proposed_splits.json").read_bytes())
    papers = json.loads(Path("input/papers.json").read_bytes())
    answers = {
        int(i): [y // 2 for y in ys]
        for i, ys in json.loads(Path("evaluation/truth.json").read_bytes()).items()
    }
    flags, probs = inputs(papers, answers)
    results = []
    for t in range(200):
        r = plan["runs"][t // 2]
        with np.load(f"verified/{t:03}.npz") as z:
            np.testing.assert_array_equal(z["feedback"], r["feedback_rows"])
            np.testing.assert_array_equal(z["panel"], r["evaluation_rows"])
            results.append(measure(r, z["logits"], z["extra"], answers, flags, probs))
        print("Completed arm", t, flush=True)
    pooled, grouped, history, counts = [np.stack(a) for a in zip(*results)]
    np.testing.assert_array_equal(counts[::2], counts[1::2])
    np.testing.assert_array_equal(history[::2], history[1::2])
    metadata = dict(trials=np.arange(1, 101), arms=["full", "abstract"])
    np.savez_compressed(
        "paired-holdout.npz",
        **metadata,
        values=pooled.reshape(100, 2, 490, 4, 2),
        methods=["Native", "Rolling calibration", "ACI", "Split 20%"],
    )
    np.savez_compressed(
        "group-trajectories.npz",
        **metadata,
        values=grouped.reshape(100, 2, 490, 2, 2, 2),
        history=history[::2],
        counts=counts[::2],
        groups=["Keyword match", "Other papers"],
        methods=["Full rolling calibration", "Group membership"],
    )


if __name__ == "__main__":
    main()
