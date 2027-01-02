# Rolling Calibration for Sequential Uncertainty Quantification in Foundation Models

Chen Cheng and Hao Wang

This repository contains the code, numerical results and figures for the paper. The three experiments measure how prediction sets change as a model receives feedback, with a target coverage of 80% at each round.

## Reproduce the results

The included data are sufficient to reproduce all five tables and the quantitative comparison plots on a CPU. With Python 3.11, run

```bash
git clone https://github.com/Moriartycc/rolling-calibration.git
cd rolling-calibration
python -m pip install -r requirements.txt
python reproduce.py all
```

The script checks the input files, recomputes the tables and compares each entry with the [paper tables](tables/). It writes the results to `build/`. For the tables alone, run `python reproduce.py tables`.

| Experiment | Paper | Figures | Run separately |
| --- | --- | --- | --- |
| [Movie ratings](experiments/movielens/) | Sections 2.2, 5.1 and Appendix E.1 | [2.2–2.4, 5.1–5.3, E.1–E.2](experiments/movielens/output/) | `python reproduce.py movielens` |
| [Reviewer recommendations](experiments/peer-review/) | Section 5.2 and Appendix E.2 | [5.4–5.6, E.3–E.4](experiments/peer-review/output/) | `python reproduce.py peer-review` |
| [White blood cell segmentation](experiments/raabin-wbc/) | Section 5.3 and Appendix E.3 | [5.7–5.9, E.5](experiments/raabin-wbc/output/) | `python reproduce.py raabin-wbc` |

Each experiment directory contains the results in `data/`, plotting code in `src/` and the paper figures in `output/`. To generate new predictions from the original datasets, see the instructions for each experiment and the code in `simulation/`. This step requires a GPU and the corresponding model weights. Predictions may vary with hardware and batch size.

## Reading the tables

At each round we evaluate all methods on the same held-out examples. [Table 5.1](tables/table-5.1.csv) reports the percentage of trajectory–round pairs for which hold-out coverage falls below 70%. It includes every round.

[Tables 5.2](tables/table-5.2.csv), [5.3](tables/table-5.3.csv), [5.4](tables/table-5.4.csv) and [E.1](tables/table-E.1.csv) summarize coverage and set size from round 101 onward. We compute absolute changes between consecutive rounds within each trajectory before averaging. The first change is from round 101 to round 102.

Coverage is a percentage. Set size counts rating levels for movie ratings and reviewer recommendations. For segmentation it is the percentage of candidate masks included in the prediction set. Changes in percentages are reported in percentage points.

## Illustrations

`python reproduce.py all` also runs the simulated example in [Figure 2.1](illustrations/output/rolling-calibration.pdf). To include the learning diagram and the MovieLens and reviewer schematics, run `python reproduce.py all --sketches` with pdfLaTeX, TikZ, Latin Modern, TeX Gyre Heros and `dsfont` installed. [Figure D.1](illustrations/src/rc-randomized-counterexample.tikz) is a TikZ fragment.

[Figure 5.7](experiments/raabin-wbc/output/tyche-nucleus.pdf) shows six examples from Raabin-WBC. Redrawing it requires the [original microscopy images and annotations](experiments/raabin-wbc/#example-images-in-figure-57).

Font metrics and panel spacing can vary across systems. The MovieLens plots used Matplotlib 3.9.0rc2. The reviewer and segmentation plots used Matplotlib 3.11.2.
