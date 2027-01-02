# MovieLens ratings

Each of 250 viewers has 50 movie orders. The first 20 ratings initialize the prompt. The viewer then rates 200 movies in sequence. At each round, the same 100 held-out movies are used to evaluate every method under both prompt schedules. The agent updates its prompt after each rating or after every ten ratings.

## Reproduce the figures

After installing the [dependencies](../../requirements.txt), run the following command from the repository root.

```bash
python reproduce.py movielens
```

This checks all 12,500 movie orders and draws [Figures 2.4, 5.1–5.3, E.1 and E.2](output/). Add `--sketches` to include the prompt and worked example in Figures 2.2 and 2.3. Figures 2.4, 5.1 and E.1 use the same 30 sampled trajectories. The first three are highlighted.

## Data

- [Trajectory files](data/trajectories/) each contain 25 viewers. The axes of `values` are viewer, movie order, prompt schedule, round, method and metric. The shape is `(25, 50, 2, 200, 5, 2)`.
- The schedules are ordered by updates every one and ten ratings. Methods are model predictions, split calibration at 20% and 50%, ACI and rolling calibration. The metrics are hold-out coverage as a fraction and mean set size in rating levels.
- [check_paths.py](src/check_paths.py) recomputes the means, absolute changes, undercoverage counts and sampled trajectories in `data/stats.npz`. [display-order.csv](data/display-order.csv) gives the permutation of anonymous viewer positions used for sampling.
- `data/local.npz` contains the results by movie and disagreement group. [aci-grid.csv](data/aci-grid.csv) contains the step-size comparisons.

## Generate predictions from MovieLens 25M

This optional run uses [MovieLens 25M](https://grouplens.org/datasets/movielens/25m/) under the [GroupLens terms](https://files.grouplens.org/datasets/movielens/ml-25m-README.html) and [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28). The experiment used NumPy, pandas, PyTorch 2.7 with CUDA and Transformers 4.57.3.

From the repository root, create a working directory in Bash.

```bash
S="$PWD/experiments/movielens/simulation"
mkdir -p runs/movielens
cd runs/movielens
```

Place `ml-25m.zip` in this directory and the model files in `model/`. The prediction index is `50 × viewer position + order`, with both positions starting at zero. Run the indices independently and combine them once all have finished.

```bash
python "$S/prepare.py"
for i in {0..12499}; do python "$S/run.py" predict --index "$i"; done
python "$S/run.py" combine
```

For the step-size and local calibration comparisons, use a C++17 compiler with OpenMP on a CPU supporting AVX2 and FMA.

```bash
g++ -std=c++17 -march=native -O3 -fopenmp "$S/sweep.cpp" -o sweep
g++ -std=c++17 -march=native -O3 -fopenmp "$S/local_kernel.cpp" -o local_kernel
./sweep inputs.bin 250 aci-grid.csv
./local_kernel inputs.bin 12500 8 movies.bin
python "$S/run.py" local
```

[prepare.py](simulation/prepare.py) estimates each movie's rating standard deviation from external viewers. To convert it to a percentile, the reference distribution gives equal total weight to each external viewer with at least 300 ratings. The Gaussian kernel calculation uses 128 quadrature points.
