# rolling-calibration

Code, numerical results and figures for **Rolling Calibration for Sequential Uncertainty Quantification in Foundation Models**.

Authors: Chen Cheng and Hao Wang.

| Experiment | Paper | Reproduce |
| --- | --- | --- |
| [Movie ratings](experiments/movielens/) | Sections 2.2 and 5.1, Appendix E.1 | `python reproduce.py movielens` |
| [Reviewer recommendations](experiments/peer-review/) | Section 5.2, Appendix E.2 | `python reproduce.py peer-review` |
| [White blood cell segmentation](experiments/raabin-wbc/) | Section 5.3, Appendix E.3 | `python reproduce.py raabin-wbc` |

## Quick start

Use Python 3.11 or later. From the repository root, run

```bash
python -m pip install -r requirements.txt
python reproduce.py all
```

This verifies the input checksums and the MovieLens trajectory aggregates, recomputes all five tables, and draws the numerical comparisons from saved results on a CPU. It also regenerates the simulated example in Figure 2.1. Run `python reproduce.py tables` for the tables alone. The commands write to `build/` and leave the paper figures in each `output/` folder unchanged.

To draw the schematics as well, install pdfLaTeX and run `python reproduce.py all --sketches`. To render the six microscopy examples, add `--raabin-data /path/to/unpacked/BMPs`. See the [Raabin-WBC instructions](experiments/raabin-wbc/) for the original data. All published PDFs are included.

## Figure map

| Figure | Content | Paper files |
| --- | --- | --- |
| 1.1, 2.1 | Sequential learning and a simulated example | [Diagrams](illustrations/output/) |
| 2.2–2.4 | MovieLens prompt, worked example and trajectories | [MovieLens](experiments/movielens/output/) |
| 5.1–5.3, E.1–E.2 | MovieLens trajectories, averages, localization and ACI step sizes | [MovieLens](experiments/movielens/output/) |
| 5.4–5.6, E.3–E.4 | Review pipeline, full papers, abstracts and group membership | [Peer review](experiments/peer-review/output/) |
| 5.7–5.9, E.5 | Nucleus boundaries, nucleus and whole-cell comparisons | [Raabin-WBC](experiments/raabin-wbc/output/) |
| D.1 | Randomized kernel counterexample | [TikZ source](illustrations/src/rc-randomized-counterexample.tikz) |

## Data and evaluation

The [tables](tables/) report percentages for coverage and percentage points for its absolute changes. Rating-set size counts rating levels. Segmentation size is the percentage of candidate masks accepted. Table 5.1 uses every feedback round and counts per-round hold-out coverage strictly below 70%. Tables 5.2–5.4 and E.1 start at round 101. They average changes between consecutive rounds within each trajectory before averaging across trajectories.

Each experiment has `data/` for results, `src/` for graphics, `output/` for paper figures and `simulation/` for prediction and calibration code. The computation from raw data uses external datasets, pretrained weights and NVIDIA GPUs. Each experiment README describes those inputs separately. The [validation notes](VALIDATION.md) record the checks and rendering environments.
