# White blood cell segmentation

Run `bash run_experiment.sh` here after installing `requirements.txt` to draw Figures 5.8, 5.9 and E.5. Each of the 100 orders pairs the same images for the nucleus and whole-cell tasks. One initial annotation and 499 subsequent annotations give 500 rounds. A separate panel of 100 images is evaluated after each update.

`data/paired-holdout.npz` contains `values` with axes trial, task, round, method and metric. The two metrics are the fraction of expert masks covered and the fraction of candidate masks accepted. Both are reported as percentages. The task and method labels are stored in the file. The paper uses columns 0, 4, 2 and 1 for model predictions, 20% split, ACI and rolling calibration.

## Example images in Figure 5.7

Download the ground truth BMP archive from [Raabin-WBC](https://raabindata.com/) and extract `Train_bmp`, `Test_bmp`, `Train_GT_bmp` and `Test_GT_bmp` into a common directory. Run

```bash
bash run_experiment.sh --raabin-data /path/to/unpacked/BMPs
```

The paper illustrates the first six held-out images in the first trial at round 500, ordered by image identifier. The archive `data/boundaries.npz` supplies the accepted boundary frequencies and the inclusion decisions. The original images and expert masks come from the BMP files. The displayed outlines summarize sets of masks. Coverage is evaluated on the whole expert mask.

## Recompute from Tyche-TS

Use a separate working directory with the four BMP folders, the original `GroundTruths_bmpformat.rar` and `GrTh.rar` archives, and the extracted `GrTh/Original` directory. The second archive supplies class names. The preparation script verifies both archives, excludes basophils without nucleus labels and selects one crop per field, giving 900 distinct fields.

Install NumPy, SciPy, Pillow, CUDA-enabled PyTorch 2.7 and the dependencies of [Tyche](https://github.com/mariannerakic/Tyche). Make its `tyche` module importable and put [the CVPR checkpoint](https://github.com/mariannerakic/Tyche/releases/download/weights/tyche_v1_model_weights_CVPR.pt) in the working directory. The code checks its SHA-256 digest before loading it. Set `S` to the absolute path of `simulation/`.

```bash
export TYCHE_ROOT="$PWD"
python "$S/prepare.py"
python "$S/replay.py"
sha256sum "$S"/*.py > run.sha256
for i in 0 1; do SLURM_ARRAY_TASK_ID=$i python "$S/worker.py" validate; done
python "$S/check.py"
for i in {2..99}; do SLURM_ARRAY_TASK_ID=$i python "$S/worker.py" full; done
python "$S/aggregate.py"
python "$S/boundaries.py"
```

The two validation orders count toward the 100 paired trials. The other 98 workers can run as a job array after the validation check passes. Each worker generates both tasks. Allow roughly 55 GB for intermediate predictions and metrics. Aggregation yields `paired-holdout.npz`. The last script reconstructs `boundaries.npz` using the saved masks from trial 1.
