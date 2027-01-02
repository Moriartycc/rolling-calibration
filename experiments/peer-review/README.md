# ICLR reviewer recommendations

The agent predicts a human reviewer's recommendation from the full manuscript or the abstract. Both versions use the same 100 paper orders. Ten initial reviews provide context for 490 feedback rounds. At each round, the agent is evaluated on a separate panel of 150 papers. Each paper receives equal weight after averaging over its recorded recommendations.

## Reproduce the figures

After installing the [dependencies](../../requirements.txt), run the following command from the repository root.

```bash
python reproduce.py peer-review
```

[Figures 5.5 and 5.6](output/) show the full-manuscript results. [Figure E.3](output/reviewer-abstract-means.pdf) includes the corresponding abstract-only results. [Figure E.4](output/reviewer-groups.pdf) compares full rolling calibration with group membership. Add `--sketches` to draw the [illustration in Figure 5.4](output/reviewer-pipeline.pdf), which uses a fictional title and an illustrative review.

## Data

- `data/paired-holdout.npz` contains `values` with axes trial, input, round, method and metric. The input is the full manuscript or the abstract. Methods are model predictions, rolling calibration, ACI and split calibration at 20%. The metrics are the fraction of recommendations covered and mean set size in rating levels.
- `data/group-trajectories.npz` adds a group axis before the metrics. The two methods are full rolling calibration and group membership. Papers are grouped by whether their title or abstract matches the [language and foundation model keywords](simulation/calibrate.py).
- [summary.csv](data/summary.csv) and [groups.csv](data/groups.csv) report the corresponding averages.

## Generate predictions from manuscripts

The optional prediction run uses the [ICLR 2026 test split of ProReviewer](https://huggingface.co/datasets/UKPLab/ProReviewer-Dataset/tree/104e9b01c5d002f3f1775d38d3f5517f828cafd3/data), [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218), NumPy, PyArrow, PyTorch 2.7 with CUDA and Transformers 4.57.3.

From the repository root, create a working directory in Bash.

```bash
S="$PWD/experiments/peer-review/simulation"
mkdir -p runs/peer-review
cd runs/peer-review
```

Save `test-00000-of-00001.parquet` as `review.parquet` in this directory and put the model files in `model/`.

```bash
python "$S/prepare.py" review.parquet
for i in {0..7}; do python "$S/read_full.py" "$i"; done
for i in {0..199}; do python "$S/infer.py" "$i"; done
python "$S/run.py"
```

The first loop produces a memo for each paper and input type. The second uses the memos and the ten most recent reviews to predict the six rating logits. Each loop can run in parallel once the preceding step is complete. Indices `2j` and `2j+1` correspond to the two inputs for trial `j`. The last command computes the overall and group results from the logits on a CPU.
