import csv
import hashlib
from pathlib import Path

import numpy as np

src = Path(__file__).resolve().parents[1] / "data"
file = src / "paired-holdout.npz"
assert (
    hashlib.sha256(file.read_bytes()).hexdigest()
    == "8d5247f11ebebb674808f2f6be8fcb435ebf132b5d3564b2b8f752961e3fd277"
)
p = np.load(file, allow_pickle=False)
assert list(p["arms"]) == ["full", "abstract"] and list(p["methods"]) == [
    "Native",
    "Rolling calibration",
    "ACI",
    "Split 20%",
]
v = p["values"][:, :, :, [0, 3, 2, 1], :] * [100, 1]
assert v.shape == (100, 2, 490, 4, 2) and np.all(np.isfinite(v))
means = v.mean(0)
change = np.abs(np.diff(v, axis=2)).mean(0)
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

out = Path.cwd()
out.mkdir(exist_ok=True)
labels = ["Model predictions", "Split (20%)", "ACI", "Rolling calibration"]
cols = ["#376BA7", "#7252A5", "#007E73", "#B94E23"]
shades = [
    ["#163B68", "#2F73B4", "#56A8E4"],
    ["#3F2677", "#7953BA", "#B291E7"],
    ["#005047", "#008677", "#2BBAAC"],
    ["#893319", "#D05A1D", "#F39837"],
]
ink = "#1D2127"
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
        "font.size": 11.5,
        "axes.labelsize": 13.3,
        "axes.titlesize": 13.75,
        "xtick.labelsize": 11.4,
        "ytick.labelsize": 11.4,
        "legend.fontsize": 13,
        "axes.linewidth": 0.67,
        "xtick.major.width": 0.64,
        "ytick.major.width": 0.64,
        "axes.axisbelow": True,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "path.simplify": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)
rows = list(csv.DictReader((src / "summary.csv").open()))
for g in range(2):
    for j, m in enumerate(["Native", "Split 20%", "ACI", "Rolling calibration"]):
        row = next(
            r
            for r in rows
            if r["method"] == m
            and r["input"] == ["Full manuscript", "Abstract only"][g]
            and r["first_checkpoint"] == "101"
        )
        b = np.array(
            [
                float(row[l])
                for l in ["coverage", "size", "mean_abs_coverage_step", "mean_abs_size_step"]
            ]
        ) * [100, 1, 100, 1]
        np.testing.assert_allclose(
            np.r_[means[g, 100:, j].mean(0), change[g, 100:, j].mean(0)], b, atol=1e-11, rtol=0
        )
x = np.arange(1, 491)
order = np.random.default_rng(20261231).permutation(len(v))
print("Highlighted trials", p["trials"][order[:3]])


def export(f, name):
    name = "reviewer-" + name.replace("-paths-3", "-paths").replace("-averages", "-means")
    f.savefig(out / (name + ".png"), dpi=138, bbox_inches="tight", pad_inches=0.044)
    f.savefig(out / (name + ".pdf"), bbox_inches="tight", pad_inches=0.044)
    plt.close(f)


pct = FuncFormatter(lambda t, _: f"{t:.0f}%")


def style(a):
    a.set_xlim(-3, 494)
    a.set_xticks([1, 101, 200, 300, 400, 490])
    a.grid(axis="y", lw=0.48, color="#d5dde6")
    a.tick_params(length=2.6, pad=2.5)
    a.axvline(101, color="#536377", lw=0.85, ls=(0, (1.15, 2.5)), zorder=4)


def target(a):
    a.yaxis.set_major_formatter(pct)
    a.axhline(80, color="#333d49", ls=(0, (4.1, 2.5)), lw=0.87, zorder=4.2)


def paths(g, nh):
    f, axs = plt.subplots(
        2,
        4,
        figsize=(11.65, 4.235),
        sharex=True,
        sharey="row",
        gridspec_kw={
            "top": 0.908,
            "bottom": 0.199 if nh == 3 else 0.15,
            "wspace": 0.097,
            "hspace": 0.102,
            "left": 0.078,
            "right": 0.99,
        },
    )
    for j, col in enumerate(cols):
        axs[0, j].set_title(f"({chr(97 + j)}) {labels[j]}", pad=6)
        for r in range(2):
            ax = axs[r, j]
            style(ax)
            ax.tick_params(axis="x", bottom=bool(r), labelsize=10.5)
            if j == 0:
                ax.set_ylabel(["Hold-out coverage", "Set size"][r])
            if r == 0:
                ax.set_ylim(-2, 102.4)
                ax.set_yticks([0, 20, 40, 60, 80, 100])
                target(ax)
            else:
                ax.set_ylim(-0.15, 6.15)
                ax.set_yticks([0, 1, 2, 3, 4, 5, 6])
            traces = v[order, g, :, j, r]
            assert traces.min() >= ax.get_ylim()[0] and traces.max() <= ax.get_ylim()[1]
            ax.plot(x, traces[nh:].T, lw=0.26, alpha=0.05, c=col, zorder=2.3)
            for k in range(nh - 1, -1, -1):
                (z,) = ax.plot(
                    x,
                    traces[k],
                    c=shades[j][k],
                    lw=[0.61, 0.68, 0.61, 1.16][j],
                    alpha=0.90,
                    zorder=5 - k * 0.1,
                )
                if j == 3:
                    z.set_path_effects([pe.withStroke(linewidth=1.68, foreground="white", alpha=0.70)])
        if nh == 3:
            pos = axs[1, j].get_position()
            mid = (pos.x0 + pos.x1) / 2
            f.legend(
                handles=[Line2D([], [], lw=1.8, c=c) for c in shades[j]],
                labels=["1", "2", "3"],
                loc="center",
                bbox_to_anchor=(mid + 0.036, 0.105),
                frameon=False,
                ncol=3,
                handlelength=1.32,
                columnspacing=0.72,
                handletextpad=0.31,
                fontsize=10.5,
                borderaxespad=0,
            )
            f.text(mid - 0.037, 0.105, "Trajectory", fontsize=10.55, ha="right", va="center")
    f.text(0.529, 0.038, "Round", ha="center", va="center", fontsize=13.3)
    export(f, ["full", "abstract"][g] + f"-paths-{nh}")


def aggregate(g):
    f, axs = plt.subplots(
        2,
        2,
        figsize=(11.45, 5.53),
        gridspec_kw={
            "top": 0.924,
            "bottom": 0.14,
            "wspace": 0.152,
            "hspace": 0.403,
            "left": 0.062,
            "right": 0.99,
        },
    )
    for i, ax in enumerate(axs.flat):
        a = means[g, :, :, i % 2] if i < 2 else change[g, :, :, i % 2]
        xx = x if i < 2 else x[1:]
        lim = [(23, 103), (0.76, 6.18), (-0.75, 25.4), (-0.052, 1.425)][i]
        ticks = [
            [30, 40, 50, 60, 70, 80, 90, 100],
            [1, 2, 3, 4, 5, 6],
            [0, 5, 10, 15, 20, 25],
            [0, 0.3, 0.6, 0.9, 1.2],
        ][i]
        style(ax)
        ax.set_ylim(lim)
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:g}"))
        if i == 0:
            target(ax)
        ax.set_title(
            [
                "(a) Mean hold-out coverage",
                "(b) Mean set size",
                "(c) Mean absolute change in coverage (pp)",
                "(d) Mean absolute change in set size",
            ][i],
            pad=5.8,
        )
        axes = [ax]
        if i >= 2:
            box = ax.get_position()
            frac = 0.743
            gap = 0.049
            ax.set_position([box.x0, box.y0, box.width, frac * box.height])
            upper = f.add_axes(
                [box.x0, box.y0 + box.height * (frac + gap), box.width, box.height * (1 - frac - gap)]
            )
            upper.set_ylim((42, 53) if i == 2 else (1.78, 4.28))
            upper.set_yticks([45, 50] if i == 2 else [2, 3, 4])
            upper.tick_params(axis="x", labelbottom=False, bottom=False)
            upper.spines["bottom"].set_visible(False)
            style(upper)
            axes.append(upper)
            assert ((a <= lim[1]) | ((a >= upper.get_ylim()[0]) & (a <= upper.get_ylim()[1]))).all()
            upper.set_title(ax.get_title(), pad=5.8)
            ax.set_title("")
            for ad, y in [(ax, 1), (upper, 0)]:
                ad.plot(
                    [0],
                    [y],
                    marker=[(-1, -0.42), (1, 0.42)],
                    markersize=6,
                    markeredgecolor=ink,
                    mew=0.86,
                    transform=ad.transAxes,
                    ls="none",
                    clip_on=False,
                )
        for z in axes:
            for j in [2, 0, 1, 3]:
                yy = a[:, j]
                z.plot(
                    xx,
                    yy,
                    c=cols[j],
                    lw=[0.66, 0.64, 0.64, 1.36][j],
                    alpha=[0.82, 0.73, 0.81, 1][j],
                    zorder=5 if j == 3 else 2.1,
                )
        if i < 2:
            assert a.min() > lim[0] and a.max() < lim[1]
    f.legend(
        handles=[Line2D([], [], lw=1.86, color=c, label=m) for c, m in zip(cols, labels)],
        loc="center",
        bbox_to_anchor=(0.525, 0.024),
        ncol=4,
        frameon=False,
        handlelength=2.04,
        handletextpad=0.46,
        columnspacing=1.85,
        fontsize=13,
    )
    f.text(0.525, 0.074, "Round", fontsize=13.2, ha="center", va="center")
    export(f, ["full", "abstract"][g] + "-averages")


for g in range(2):
    for nh in [3]:
        paths(g, nh)
    aggregate(g)
