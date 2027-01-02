"""Reproduce the paper tables and figures from the included data on a CPU."""

import argparse
import csv
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EX = ROOT / "experiments"
TASKS = ["movielens", "peer-review", "raabin-wbc"]
SCRIPTS = {
    "movielens": [
        ("box",),
        ("paths", 1),
        ("paths", 10),
        ("means",),
        ("steps",),
        ("groups",),
        ("gaussian",),
    ],
    "peer-review": [("figures",), ("groups",)],
    "raabin-wbc": [("figures",)],
    "illustrations": [("plot",)],
}


def tables(out):
    """Recompute mean absolute changes within paths before averaging."""
    results = {}
    common = ["Model predictions", "ACI", "Rolling calibration"]
    headings = ["coverage_pct", "size", "coverage_change_pp", "size_change"]
    with np.load(EX / "movielens/data/stats.npz") as a:
        assert a["means"].shape == (2, 200, 6, 2)
        assert a["changes"].shape == (2, 199, 6, 2)
        # Index 100 is round 101 for means, and the 101 -> 102 transition for changes.
        for i, label in enumerate(["5.2", "E.1"]):
            mean = a["means"][i, 100:].mean(0)
            change = a["changes"][i, 100:].mean(0)
            values = np.column_stack((mean, change))[[0, 4, 5, 2, 1]] * [100, 1, 100, 1]
            results[label] = (
                common[:1] + ["Split (20%)", "Split (50%)"] + common[1:],
                headings,
                values,
            )
        low = [a["below"][:, [0, 2, 1]].T * (100 / (250 * 50 * 200))]
    for name, label, split, arms, size_scale in [
        ("peer-review", "5.3", 3, ["full", "abstract"], 1),
        ("raabin-wbc", "5.4", 4, ["nucleus", "whole_cell"], 100),
    ]:
        with np.load(EX / name / "data/paired-holdout.npz") as a:
            vals = a["values"][:, :, :, [0, split, 2, 1], :]
            assert vals.shape == (100, 2, 490 if split == 3 else 500, 4, 2)
        low.append((vals[:, :, :, [0, 2, 3], 0] < 0.70).mean((0, 2)).T * 100)
        late = vals[:, :, 100:] * [100, size_scale]
        mean = late.mean(axis=2)
        change = np.abs(np.diff(late, axis=2)).mean(axis=2)
        values = np.hstack(np.concatenate([mean, change], axis=-1).mean(0))
        cols = (
            headings
            if size_scale == 1
            else ["coverage_pct", "size_pct", "coverage_change_pp", "size_change_pp"]
        )
        results[label] = (
            common[:1] + ["Split (20%)"] + common[1:],
            [arm + "_" + c for arm in arms for c in cols],
            values,
        )
    results["5.1"] = (
        common,
        ["ml_each", "ml_every_10", "full", "abstract", "nucleus", "whole_cell"],
        np.column_stack(low),
    )
    count = 0
    out.mkdir(exist_ok=True, parents=True)
    for label, (methods, cols, numbers) in sorted(results.items()):
        rows = []
        for method, row in zip(methods, numbers):
            fields = [
                format(x, ".2f" if label == "5.1" or i % 4 < 2 else ".3f") for i, x in enumerate(row)
            ]
            rows.append([method] + fields)
        reference = ROOT / "tables" / f"table-{label}.csv"
        with reference.open(newline="", encoding="utf8") as f:
            expected = list(csv.reader(f))
        computed = [["method"] + cols, *rows]
        if computed != expected:
            for i, row in enumerate(computed):
                if i >= len(expected) or row != expected[i]:
                    raise ValueError(f"Table {label}, {row[0]} differs from {reference.name}")
            raise ValueError(f"Unexpected row count in {reference.name}")
        count += numbers.size
        with (out / f"table-{label}.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["method"] + cols)
            writer.writerows(rows)
    assert count == 122
    print(f"Checked {count} entries in five tables.")


def render(name, out, sketches=False, images=None):
    folder = (EX if name in TASKS else ROOT) / name
    source = folder / "src"
    jobs = list(SCRIPTS[name])
    tex = None
    if sketches:
        if name == "movielens":
            jobs += [("MovieLens-prompt-compact",), ("MovieLens-compact",)]
            tex = "MovieLens-compact"
        if name == "peer-review":
            jobs += [("illustration",)]
        if name == "illustrations":
            tex = "sequential-learning-midpoint"
    if images and name == "raabin-wbc":
        jobs += [("examples", images.resolve())]
    expected = {x.name for x in (folder / "output").glob("*.pdf")}
    if not sketches:
        expected -= {
            "MovieLens-compact.pdf",
            "MovieLens-prompt-compact.pdf",
            "reviewer-pipeline.pdf",
            "sequential-learning-midpoint.pdf",
        }
    if not images:
        expected.discard("tyche-nucleus.pdf")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        for script, *params in jobs:
            command = [sys.executable, "-B", str(source / (script + ".py")), *map(str, params)]
            result = subprocess.run(command, cwd=work, capture_output=True)
            if result.returncode:
                sys.stderr.buffer.write(result.stdout + result.stderr)
                result.check_returncode()
        if tex:
            shutil.copyfile(source / (tex + ".tex"), work / (tex + ".tex"))
            cmd = [
                "pdflatex",
                "-no-shell-escape",
                "-interaction=nonstopmode",
                "-halt-on-error",
                tex + ".tex",
            ]
            # TikZ resolves positions relative to the page on the second pass.
            for _ in range(2):
                result = subprocess.run(cmd, cwd=work, capture_output=True)
                if result.returncode:
                    sys.stderr.buffer.write(result.stdout[-2500:] + result.stderr)
                    result.check_returncode()
        dest = out / name
        dest.mkdir(exist_ok=True, parents=True)
        for file in sorted(expected):
            path = next(work.rglob(file), None)
            if path is None:
                raise FileNotFoundError(f"{name} did not produce {file}")
            assert path.read_bytes().startswith(b"%PDF")
            shutil.copyfile(path, dest / file)
        print(f"{name} generated {len(expected)} PDFs in {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["all", "tables", *SCRIPTS], nargs="?", default="all")
    parser.add_argument("--output", type=Path, default=ROOT / "build")
    parser.add_argument(
        "--sketches", action="store_true", help="Also render the schematics with pdfLaTeX"
    )
    parser.add_argument("--raabin-data", type=Path, help="Extracted Raabin BMP folder for Figure 5.7")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run Python without -O so all data checks are enabled.")
    args.output = args.output.resolve()
    if (
        any(
            args.output.is_relative_to(ROOT / folder)
            for folder in ("tables", "experiments", "illustrations", ".git")
        )
        or args.output == ROOT
    ):
        parser.error("Choose a build directory separate from the reference files.")
    for line in (ROOT / "DATA.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if args.study not in {"all", "tables"} and not name.startswith(f"experiments/{args.study}/"):
            continue
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input checksum mismatch for {name}")
    if args.study in {"all", "tables", "movielens"}:
        subprocess.run([sys.executable, "-B", str(EX / "movielens/src/check_paths.py")], check=True)
    if args.study in {"all", "tables"}:
        tables(args.output / "tables")
    for task in SCRIPTS:
        if args.study in {"all", task}:
            render(task, args.output, args.sketches, args.raabin_data)


if __name__ == "__main__":
    main()
