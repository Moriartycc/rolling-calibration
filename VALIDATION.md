# Reproduction checks

## Numerical results

- The manuscript has 122 numerical entries across Tables 5.1–5.4 and E.1. `reproduce.py tables` recomputes them from the study data and checks the printed values in `tests/printed.csv`.
- MovieLens includes all 12,500 paired orders, both schedules and the five methods reported in the paper. The checker rebuilds the means, mean absolute changes and undercoverage counts from the trajectories. It also reproduces the random selection of the 30 displayed paths. We checked the raw-data preparation against the 250 study viewers and the external features, and replayed two orders from the saved predictions.
- The reviewer calibration and keyword analysis were replayed from archived logits for all 200 arms. The results agreed with the released arrays in every round.
- The segmentation arrays were checked against the 200 archived task files. We reconstructed the six illustrated boundary fields and inclusion decisions from the first nucleus trial.
- The numerical checks use the original predictions. Rerunning a foundation model may produce hardware- and version-dependent differences.

## Rendering

`DATA.sha256` records the released numerical inputs. The reference PDFs use the paper's filenames. Matplotlib renders fonts and bounding boxes slightly differently across releases. The original MovieLens plots used NumPy 1.26.4 and Matplotlib 3.9.0rc2. The reviewer and segmentation comparison plots used NumPy 2.4.6 and Matplotlib 3.11.2. Each version was tested separately. The MovieLens and reviewer cartoons use Segoe UI when available and otherwise fall back to DejaVu.

The optional `--sketches` command uses pdfLaTeX with TikZ, Latin Modern, TeX Gyre Heros, geometry, amsmath, amssymb, graphicx and dsfont. The Appendix D counterexample is supplied as a TikZ fragment for direct inclusion in the paper.
