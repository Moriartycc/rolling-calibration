# ICLR reviewer recommendations

Run `bash run_experiment.sh` here after installing `requirements.txt`. Figures 5.5 and 5.6 use full papers. Figures E.3 and E.4 show the abstract comparison and the keyword groups. Add `--sketches` for Figure 5.4. Its fictional title, example probabilities and paraphrased comments illustrate the procedure. The numerical comparisons use direct logits.

## Data

The same 100 orders are used for the full-manuscript and abstract-only inputs. Each order draws 500 papers for sequential feedback, including 10 initial reviews, and a disjoint panel of 150 papers. At each of 490 rounds we average over recorded recommendations within each held-out paper and then weight papers equally.

- `data/paired-holdout.npz` contains `values` with axes trial, input, round, method and metric. Input order is full manuscript, abstract. Method order is model predictions, rolling calibration, ACI and 20% split. Coverage is a proportion and size counts rating levels.
- `data/group-trajectories.npz` contains `values` with axes trial, input, round, method, group and metric. The two methods are full rolling calibration and group membership. The groups distinguish papers with a keyword match in the title or abstract from the remaining papers. The labels, panel counts and history counts are included.
- `data/summary.csv` and `data/groups.csv` give independent checks of the plotting inputs.

## Recompute from manuscripts

Obtain the [ICLR 2026 test split of ProReviewer](https://huggingface.co/datasets/UKPLab/ProReviewer-Dataset/tree/104e9b01c5d002f3f1775d38d3f5517f828cafd3/data) and [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218). Use a separate working directory with the test file named `review.parquet` and the checkpoint under `model/`. Set `S` to the absolute path of `simulation/`. Use NumPy, PyArrow, PyTorch 2.7 with CUDA and Transformers 4.57.3.

```bash
python "$S/prepare.py" review.parquet
for i in {0..7}; do python "$S/read_full.py" "$i"; done
# After all eight reader shards have finished, run 200 arms.
for i in {0..199}; do python "$S/infer.py" "$i"; done
python "$S/run.py"
```

Run the readers and the prediction arms as separate job arrays for parallel execution. Within each phase the indices are independent. Indices `2*j` and `2*j+1` use the same feedback and panel for trial `j`. The reader has access to the paper text, and the predictor sees a memo and the latest ten revealed reviews. Logits for the six rating labels and all additional historical comparisons are saved under `verified/`. The final command uses these logits on CPU and writes `paired-holdout.npz` and `group-trajectories.npz`. The ordinal score uses cumulative probability strictly ahead of a label, with a numerically stable transformation for upper-tail probabilities. The original manuscripts and review text are obtained from the source dataset.
