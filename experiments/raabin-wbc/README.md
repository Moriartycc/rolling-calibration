# White blood cell segmentation

The two tasks are to segment the nucleus and the whole cell. Each of 100 image orders pairs the tasks on the same images. One initial annotation and 499 subsequent annotations give 500 rounds. At each round the model is evaluated on a separate panel of 100 images.

## Reproduce the figures

After installing the [dependencies](../../requirements.txt), run the following command from the repository root.

```bash
python reproduce.py raabin-wbc
```

This draws [Figures 5.8, 5.9 and E.5](output/) from `data/paired-holdout.npz`. The axes of `values` are trial, task, round, method and metric. The file includes the task and method labels. The paper compares model predictions, split calibration at 20%, ACI and rolling calibration.

Coverage is the fraction of expert masks that belong to the prediction set. Set size is the fraction of candidate masks that belong to it. Both are reported as percentages.

## Example images in Figure 5.7

[Figure 5.7](output/tyche-nucleus.pdf) shows the first six held-out images from the first nucleus trial at round 500, ordered by image ID. The superimposed boundaries illustrate the range of accepted masks. Coverage is evaluated on the entire expert mask.

To redraw the figure, extract `GroundTruths_bmpformat.rar` from [Raabin-WBC](https://raabindata.com/) into `runs/raabin-wbc/` under the repository root. This directory should contain `Train_bmp`, `Test_bmp`, `Train_GT_bmp` and `Test_GT_bmp`. The boundary frequencies and inclusion decisions are in `data/boundaries.npz`.

```bash
python reproduce.py raabin-wbc --raabin-data runs/raabin-wbc
```

## Generate predictions with Tyche-TS

The optional prediction run requires NumPy, SciPy, Pillow, PyTorch 2.7 with CUDA and the [Tyche source and dependencies](https://github.com/mariannerakic/Tyche). Install Tyche so that `from tyche import tychets` works in Python. Allow about 55 GB for intermediate predictions and metrics.

In `runs/raabin-wbc/`, keep the four image directories above, the two Raabin-WBC archives `GroundTruths_bmpformat.rar` and `GrTh.rar`, the extracted directory `GrTh/Original` and [the Tyche checkpoint](https://github.com/mariannerakic/Tyche/releases/download/weights/tyche_v1_model_weights_CVPR.pt). The second archive provides cell types. Preparation excludes basophils without nucleus annotations and chooses one crop per field, yielding 900 images.

Run these commands in Bash from the repository root.

```bash
S="$PWD/experiments/raabin-wbc/simulation"
cd runs/raabin-wbc
python "$S/prepare.py"
python "$S/replay.py"
sha256sum "$S"/*.py > run.sha256
for i in 0 1; do python "$S/worker.py" "$i"; done
python "$S/check.py"
for i in {2..99}; do python "$S/worker.py" "$i"; done
python "$S/aggregate.py"
python "$S/boundaries.py"
```

The first two orders are checked against direct rank calculations and count toward the 100 paired trials. The remaining orders can run independently. The last two commands write `paired-holdout.npz` and `boundaries.npz`.
