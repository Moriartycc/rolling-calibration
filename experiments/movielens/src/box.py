"""MovieLens, 30 randomly sampled trajectories with the first three highlighted.
Boxplots use one mean absolute adjacent-round change for each of the 30
sampled paths per method, within the plotted rounds. Coverage in percentage
points and mean set size in rating levels. No smoothing or pooling over rounds
before differencing. The highlighted three are included in the 30.
One fixed viewer and movie order per trajectory, held-out movies fixed across
rounds and methods. The first full 100-feedback window is at round 101.
"""

from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import csv
import math

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

HERE = Path.cwd()
sample = np.load(Path(__file__).resolve().parents[1] / "data/stats.npz")["paths"][:, 0, :, :3, :]
assert sample.shape == (30, 200, 3, 2)
ink = "#171717"
colors = ["#376BA7", "#B94E23", "#007B70"]
ref = "#53596A"
names = ["Model predictions", "Rolling calibration", "ACI"]
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.edgecolor": ink,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "font.size": 10,
        "axes.labelsize": 11.65,
        "axes.titlesize": 12.1,
        "xtick.labelsize": 9.9,
        "ytick.labelsize": 9.9,
        "legend.fontsize": 9,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "axes.axisbelow": True,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "path.simplify": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


# Each column of this array identifies the same sampled trajectory.
shades = [
    ["#163B68", "#2F73B4", "#56A8E4"],
    ["#893319", "#D05A1D", "#F39837"],
    ["#005047", "#008677", "#2BBAAC"],
]
# Stored data order is model, rolling calibration, ACI. Match the Section 5 order.
order = [0, 2, 1]
sample = sample[:, :, order, :]
colors = [colors[k] for k in order]
shades = [shades[k] for k in order]
names = [names[k] for k in order]
assert names == ["Model predictions", "ACI", "Rolling calibration"]


def summarize(start, data):
    metrics = np.abs(np.diff(data, axis=1)).mean(1) * [100.0, 1.0]
    assert metrics.shape == (30, 3, 2)
    with (HERE / f"movielens-trajectory-boxplots-{start}-200.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "first_round",
                "last_round",
                "trajectory",
                "method",
                "number_of_transitions",
                "mean_absolute_change_in_coverage_pp",
                "mean_absolute_change_in_set_size",
            ]
        )
        for i, path in enumerate(data):
            for j, name in enumerate(names):
                values = [
                    math.fsum(abs(float(b) - float(a)) for a, b in zip(y, y[1:])) * scale / (len(y) - 1)
                    for y, scale in zip(path[:, j, :].T, [100, 1])
                ]
                np.testing.assert_allclose(metrics[i, j], values, atol=1e-12, rtol=0)
                w.writerow([start, 200, i + 1, name, len(path) - 1, *values])
    return metrics


def draw_boxes(a, values, r):
    # Standard Tukey boxplots: quartiles, median and 1.5 IQR whiskers.
    assert values.shape == (30, 3) and np.isfinite(values).all()
    for j, c in enumerate(colors):
        x = values[:, j]
        dark = shades[j][0]
        parts = a.boxplot(
            x,
            positions=[j + 1],
            widths=0.54,
            whis=1.5,
            showfliers=True,
            patch_artist=True,
            manage_ticks=False,
            boxprops=dict(edgecolor=c, facecolor=mpl.colors.to_rgba(c, 0.29), linewidth=1.08),
            medianprops=dict(color=dark, linewidth=1.53, solid_capstyle="butt"),
            whiskerprops=dict(color=c, linewidth=0.94),
            capprops=dict(color=c, linewidth=0.94),
            flierprops=dict(
                marker="o",
                markersize=3.3,
                markeredgecolor=c,
                markerfacecolor="white",
                markeredgewidth=0.93,
            ),
        )
        q1, median, q3 = np.percentile(x, [25, 50, 75])
        np.testing.assert_allclose(parts["medians"][0].get_ydata(), [median, median])
        limits = parts["boxes"][0].get_path().vertices[:, 1]
        np.testing.assert_allclose([limits.min(), limits.max()], [q1, q3])
        out = x[(x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))]
        np.testing.assert_allclose(np.sort(parts["fliers"][0].get_ydata()), np.sort(out))
    a.set_ylim(0, [4.7, 0.6][r])
    a.set_yticks([0, 1, 2, 3, 4] if r == 0 else [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    if r:
        a.yaxis.set_major_formatter(
            FuncFormatter(lambda x, pos: "0" if abs(x) < 0.0001 else f"{x:.1f}")
        )
    assert 0 <= values.min() <= values.max() <= a.get_ylim()[1]
    a.set_ylabel(["Percentage points", "Rating levels"][r], labelpad=2)
    a.set_xlim(0.47, 3.53)
    a.set_xticks([1, 2, 3], [name.replace(" ", "\n") for name in names])
    a.tick_params(length=2.6, pad=2.45, top=False)
    a.tick_params(axis="x", length=0, pad=4, labelsize=9.4)
    a.grid(axis="y", lw=0.48, color="#E2E5E9")
    if not r:
        a.set_title("(d) Mean absolute change", pad=7)


def draw(start, pdf):
    data = sample[:, start - 1 :]
    t = np.arange(1, 201)[start - 1 :]
    stem = "movielens-trajectories"
    metrics = summarize(start, data)
    # Preserve the panel dimensions and trim the space below the trajectory keys.
    height = 4.86

    def anchor(frac):
        return 1 - (1 - frac) * 5.08 / height

    fig = plt.figure(figsize=(9.65, height), dpi=175)
    gs = fig.add_gridspec(
        2,
        5,
        width_ratios=[1, 1, 1, 0.13, 1.13],
        left=0.077,
        right=0.981,
        top=anchor(0.926),
        bottom=anchor(0.194),
        wspace=0.163,
        hspace=0.394,
    )
    ax = np.array([[fig.add_subplot(gs[r, j]) for j in [0, 1, 2, 4]] for r in range(2)])
    for j in range(3):
        ax[0, j].set_title("(" + chr(j + 97) + ") " + names[j], pad=7)
    for r in range(2):
        for j, c in enumerate(colors):
            a = ax[r, j]
            p = (200 - start) * 0.026
            a.set_xlim(t[0] - p, 200 + p)
            a.set_xticks([start, 125, 150, 175, 200])
            a.tick_params(length=2.6, pad=2.45, top=False)
            a.tick_params(labelleft=(j == 0))
            a.grid(axis="y", lw=0.48, color="#E2E5E9")
            if r == 0:
                a.set_ylim(0.385 if start >= 100 else -0.018, 1.017)
                a.set_yticks(
                    [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
                    if start >= 100
                    else [0, 0.2, 0.4, 0.6, 0.8, 1.0]
                )
                a.yaxis.set_major_formatter(FuncFormatter(lambda z, pos: f"{z:.0%}"))
            else:
                a.set_ylim(1.84 if start >= 100 else -0.16, 10.16)
                a.set_yticks([2, 4, 6, 8, 10] if start >= 100 else [0, 2, 4, 6, 8, 10])
            if j == 0:
                a.set_ylabel(["Hold-out coverage", "Set size"][r], labelpad=3)
            a.set_xlabel("Round", labelpad=2)
            y = data[:, :, j, r]
            assert a.get_ylim()[0] <= y.min() and a.get_ylim()[1] >= y.max()
            paths = a.plot(t, y[3:].T, color=c, lw=0.45, alpha=0.25, zorder=2.4)
            if r == 0:
                a.axhline(0.8, ls=(0, (3.6, 2.7)), color="#272F3B", lw=0.87, zorder=3)
            for i in [2, 1, 0]:
                (line,) = a.plot(
                    t,
                    y[i],
                    c=shades[j][i],
                    lw=1.12,
                    zorder=5 - 0.2 * i,
                    path_effects=[
                        patheffects.withStroke(linewidth=1.90, foreground="white", alpha=0.86)
                    ],
                )
                paths.insert(0, line)
            assert len(paths) == 30
            np.testing.assert_array_equal(np.stack([l.get_ydata() for l in paths]), y)
        draw_boxes(ax[r, 3], metrics[:, :, r], r)
    # Use the same key for the coverage and set size panels in each column.
    keys = []
    for j in range(3):
        bounds = ax[1, j].get_position()
        mid = (bounds.x0 + bounds.x1) / 2
        handles = [Line2D([], [], color=col, lw=1.55) for col in shades[j]]
        key = fig.legend(
            handles=handles,
            labels=["1", "2", "3"],
            loc="center",
            bbox_to_anchor=(mid + 0.039, anchor(0.078)),
            borderaxespad=0,
            borderpad=0,
            ncol=3,
            handlelength=1.24,
            columnspacing=0.64,
            handletextpad=0.36,
            fontsize=10.4,
            frameon=False,
        )
        label = fig.text(
            mid - 0.03, anchor(0.078), "Trajectory", va="center", ha="right", fontsize=10.4
        )
        keys.append((key, label))
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()

    def extent(item):
        return item.get_window_extent(rend).transformed(inv)

    for j, (key, label) in enumerate(keys):
        K, T = extent(key), extent(label)
        assert 0 < T.x0 < T.x1 < K.x0 < K.x1 < 1, (T, K)
        assert 0 < min(K.y0, T.y0), (K, T)
        for a in ax[:, j]:
            B = a.get_tightbbox(rend).transformed(inv)
            assert 0 <= B.x0 < B.x1 <= 1 and max(K.y1, T.y1) < B.y0 < B.y1 <= 1, (B, K, T)
    for i in range(2):
        B = ax[i, 3].get_tightbbox(rend).transformed(inv)
        A = ax[i, 2].get_tightbbox(rend).transformed(inv)
        assert 0 <= B.x0 < B.x1 <= 1 and 0 < B.y0 < B.y1 <= 1, (A, B)
        assert A.x1 < B.x0, (A, B)
    for j in range(4):
        upper = ax[0, j].get_tightbbox(rend).transformed(inv)
        lower = ax[1, j].get_tightbbox(rend).transformed(inv)
        assert lower.y1 < upper.y0, (lower, upper)
    for a in ax[:, 3]:
        ticks = [extent(label) for label in a.get_xticklabels()]
        assert all(left.x1 < right.x0 for left, right in zip(ticks, ticks[1:])), ticks
    fig.savefig(HERE / (stem + ".pdf"))
    if pdf:
        pdf.savefig(fig)
    fig.savefig(HERE / (stem + ".png"), dpi=163)
    plt.close(fig)


draw(101, None)
