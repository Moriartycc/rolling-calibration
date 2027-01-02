"""Recreate the paired reviewer trials from the original ICLR 2026 split."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

PILOT_SEED = 2026121108
DESIGN_SEED = 2026121401
ORDERS, FEEDBACK, PANEL, WINDOW = 100, 500, 150, 100
FINGERPRINT = "c9cb7de219be6e4455fcb594ec8be39f8c0bdf5dcfc575d588774d33fd73e10b"
ROOT = Path(__file__).resolve().parent


def abstract(text):
    text = text.strip()
    sections = re.split(r"(?m)^#{1,6}\s+", text)
    if not text.startswith("## Abstract") or len(sections) <= 2:
        return None
    s = re.sub(r"^Abstract\s+(?:Abstract\s+)?", "", sections[1]).strip()
    return s if 200 <= len(s) <= 3000 else None


def sample():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("parquet", type=Path)
    args = ap.parse_args()
    assert hashlib.sha256(args.parquet.read_bytes()).hexdigest() == FINGERPRINT
    rows = pq.read_table(args.parquet).to_pylist()
    assert len(rows) == len(set(r["paper_id"] for r in rows)) == 1000
    perm = np.random.default_rng(PILOT_SEED).permutation(1000)
    pilot = set(map(int, np.r_[perm[:120], perm[500:524]]))
    assert len(pilot) == 144
    eligible, exceptions = [], []
    for i, row in enumerate(rows):
        if i in pilot:
            continue
        if abstract(row["markdown"]["content"]) is None:
            exceptions.append(i)
            continue
        assert row["reviews"] and all(
            q["initial_rating"] in (0, 2, 4, 6, 8, 10) for q in row["reviews"]
        )
        eligible.append(i)
    assert len(eligible) == 844
    counter = [Counter(), Counter()]
    designs = []
    for j in range(ORDERS):
        # All indices are 0-based. Independent seeds by run and by purpose.
        def rng(purpose):
            return np.random.default_rng([DESIGN_SEED, j, purpose])

        draw = rng(0).permutation(eligible)
        path = draw[:FEEDBACK].tolist()
        panel = draw[FEEDBACK : FEEDBACK + PANEL].tolist()
        assert len(set(path + panel)) == FEEDBACK + PANEL
        assert not (set(path + panel) & (pilot | set(exceptions)))
        pick = rng(1)
        reviewers = [int(pick.integers(len(rows[i]["reviews"]))) for i in path]
        counter[0].update(path)
        counter[1].update(panel)
        designs.append(
            dict(
                run=j + 1,
                feedback_rows=path,
                feedback_review_indices=reviewers,
                evaluation_rows=panel,
                mark_seed=[DESIGN_SEED, j, 2],
                category_priority_seed=[DESIGN_SEED, j, 3],
            )
        )
    assert len({tuple(sorted(r["evaluation_rows"])) for r in designs}) == ORDERS
    assert all(set(c) == set(eligible) for c in counter)
    Path("proposed_splits.json").write_text(
        json.dumps(dict(eligible_rows=eligible, runs=designs)), encoding="utf8"
    )


import sys


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf8")


def main():
    source = Path(sys.argv[1])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == FINGERPRINT
    rows = pq.read_table(source).to_pylist()
    plan = json.loads(Path("proposed_splits.json").read_text())
    eligible = set(plan["eligible_rows"])
    perm = np.random.default_rng(PILOT_SEED).permutation(1000)
    assert not eligible.intersection(np.r_[perm[:120], perm[500:524]])
    assert len(eligible) == 844 and len(plan["runs"]) == 100
    truth, papers = {}, {}
    for i in sorted(eligible):
        r = rows[i]
        full = r["markdown"]["content"].strip()
        short = abstract(full)
        assert short and short in full and r["title"]
        assert not any("@@CURRENT@@" in x for x in [full, short, r["title"]])
        papers[i] = dict(id=r["paper_id"], title=r["title"], full=full, abstract=short)
        rev = [
            dict(
                rating=x["initial_rating"],
                strengths=x["strengths"] or "",
                weaknesses=x["weaknesses"] or "",
            )
            for x in r["reviews"]
        ]
        truth[i] = [x["rating"] for x in rev]
        assert set(truth[i]) <= {0, 2, 4, 6, 8, 10} and truth[i]
        dump(f"feedback/{i:03}.json", rev)
    for j, run in enumerate(plan["runs"]):
        path, panel = run["feedback_rows"], run["evaluation_rows"]
        assert run["run"] == j + 1 and len(path) == 500 and len(panel) == 150
        assert len(set(path + panel)) == 650 and set(path + panel) <= eligible
        assert len(run["feedback_review_indices"]) == 500
        assert all(0 <= k < len(truth[i]) for i, k in zip(path, run["feedback_review_indices"]))
    dump("input/papers.json", papers)
    dump("evaluation/truth.json", truth)
    print(len(papers), "papers", sum(map(len, truth.values())), "ratings", len(plan["runs"]), "orders")
    sample = np.random.default_rng(412).choice(sorted(eligible), 5, replace=False)
    for i in list(sample) + [
        min(eligible, key=lambda i: len(papers[i]["abstract"])),
        max(eligible, key=lambda i: len(papers[i]["abstract"])),
    ]:
        x = papers[i]
        print(
            i,
            len(x["abstract"]),
            len(x["full"]),
            ascii(x["title"][:45]),
            ascii(x["abstract"][:88]),
            ascii(x["abstract"][-48:]),
        )
    print("lengths", np.percentile([len(p["full"]) for p in papers.values()], [0, 50, 95, 100]))


if __name__ == "__main__":
    sample()
    main()
