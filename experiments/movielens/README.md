# MovieLens ratings

Run `bash run_experiment.sh` in this directory after installing `requirements.txt`. The command checks all 12,500 orders under both prompt schedules and draws Figures 2.4, 5.1–5.3, E.1 and E.2. Add `--sketches` to draw Figures 2.2 and 2.3.

## Files and study design

For each of 250 viewers and 50 movie orders, 20 ratings initialize the prompt, 200 arrive sequentially, and a separate panel of 100 movies estimates coverage and set size at every round. The same panel is used for all methods and both prompt schedules within a trajectory. Figures 2.2 and 2.3 illustrate a selected order. The 30 trajectories in Figures 2.4, 5.1 and E.1 use the same sample.

- `data/trajectories/` contains ten archives, each with an array named `values` of shape `(25, 50, 2, 200, 5, 2)`. Axes are anonymous viewer, order, schedule (every rating or every tenth rating), round, method and metric. Method order is model predictions, 20% split, 50% split, ACI and rolling calibration. The two metrics are coverage as a fraction and size in rating levels. These are hold-out summaries with randomized ties integrated over the candidate.
- `src/check_paths.py` recomputes Table 5.1 counts, per-round means, absolute changes and the 30 paths from these files. `data/display-order.csv` maps the plotting order to the anonymous array positions. `data/stats.npz` caches the corresponding quantities in the original evaluation order, which includes an unused frozen-split column.
- `data/local.npz` gives the disagreement measure, appearance counts, title-level results for the full and 11 Gaussian rules, and round-level results for the two groups. `data/aci-grid.csv` gives the fixed and decaying step-size comparisons.

## Recompute from the original ratings

Use a separate working directory. Obtain [MovieLens 25M](https://grouplens.org/datasets/movielens/25m/) from GroupLens and observe the [dataset terms](https://files.grouplens.org/datasets/movielens/ml-25m-README.html). Cite Harper and Konstan (2015), *The MovieLens Datasets*. No raw rating file or MovieLens user identifiers are distributed here.

Set `S` to the absolute path of this experiment's `simulation` directory. Put `ml-25m.zip` in the working directory and download [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) at the linked revision into `model/`. The GPU runs used PyTorch 2.7 and Transformers 4.57.3. Install NumPy and pandas for preparation.

```bash
python "$S/prepare.py"
python "$S/run.py" predict --index 0
# Run each remaining index from 1 through 12499 once, e.g. as a job array.
python "$S/run.py" combine
```

Preparation reconstructs the cohorts from seeds. An initial draw of 300 movies supplies the first 200 and the fixed panel. The last 20 feedback movies are drawn from an additional 50 eligible titles. The script preserves the initial viewer positions for the random seeds. The inference driver requests the union of the movies needed by each prompt. The paper runs reused cached prediction batches. Regenerating predictions on other hardware or with different batching can change individual model responses.

For the ACI sweep and localized comparisons use Linux with OpenMP and AVX2/FMA support. Run the following from the same working directory after combining all orders.

```bash
g++ -std=c++17 -march=native -O3 -fopenmp "$S/sweep.cpp" -o sweep
g++ -std=c++17 -march=native -O3 -fopenmp "$S/local_kernel.cpp" -o local_kernel
./sweep inputs.bin 250 aci-grid.csv
./local_kernel inputs.bin 12500 8 movies.bin
python "$S/run.py" local
```

The external sample excludes every study and development viewer. Movie-specific standard deviations use the external ratings. The reference CDF gives equal total weight to each eligible external viewer with at least 300 ratings. The Gaussian calculation uses 128 quadrature points. The files `stats.npz`, `aci-grid.csv` and `local.npz` can be compared with the distributed plotting inputs.
