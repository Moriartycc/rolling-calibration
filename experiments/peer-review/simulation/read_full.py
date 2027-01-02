"""One memo for each eligible paper and input type. No feedback file access."""

import json
from pathlib import Path
from time import monotonic

import torch
from reviewer import ARMS, Agent, save


def main():
    import sys

    idx = int(sys.argv[1])
    assert 0 <= idx < 8 and torch.cuda.is_available()
    torch.manual_seed(20261211)
    papers = json.loads(Path("input/papers.json").read_text(encoding="utf8"))
    indices = json.loads(Path("proposed_splits.json").read_text())["eligible_rows"]
    assert len(indices) == len(papers) == 844 and set(map(str, indices)) == set(papers)
    agent = Agent()
    count = 0
    for i in indices[idx::8]:
        paper = papers[str(i)]
        for arm in ARMS:
            output = Path(f"memos/{arm}/{i:03}.json")
            if not output.exists():
                start = monotonic()
                memo = agent.read(paper, arm)
                save(output, dict(memo, paper=paper["id"], row=i, arm=arm, seconds=monotonic() - start))
            m = json.loads(output.read_text())
            assert m["row"] == i and m["paper"] == paper["id"] and m["arm"] == arm
            assert m["memo"].strip() and "@@CURRENT@@" not in m["memo"]
            print(i, arm, m["source_tokens"], m["memo_tokens"], m["chunks"], round(m["seconds"], 2))
            count += 1
    assert count == 2 * len(indices[idx::8])
    save(f"jobs/read-{idx}.ok", dict(count=count, shard=idx))


if __name__ == "__main__":
    main()
