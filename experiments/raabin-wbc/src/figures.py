"""Nucleus and whole-cell segmentation results."""

from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

p = np.load(Path(__file__).resolve().parents[1] / "data/paired-holdout.npz", allow_pickle=False)
index = [0, 4, 2, 1]
assert p["methods"][index].tolist() == ["Tyche output", "Split 20%", "ACI", "Rolling calibration"]
raw = p["values"][:, :, :, index, :]
assert raw.shape == (100, 2, 500, 4, 2)
v = raw * 100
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
tasks = ["nucleus", "whole-cell"]
x = np.arange(1, 501)
sel = np.random.default_rng(20261231).permutation(100)[:30]
print("Trial subset, zero-based:", sel)


def export(fig, name):
    fig.savefig(name + ".png", dpi=145, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(name + ".pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def common(ax):
    ax.grid(axis="y", lw=0.47, color="#d5dde6")
    ax.tick_params(length=2.6, pad=2.3)


def nominal(ax):
    ax.axhline(80, color="#333d49", ls=(0, (4.2, 2.5)), lw=0.87, zorder=4.5)


pct = FuncFormatter(lambda z, _: f"{z:g}%")


def paths(g):
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(11.65, 4.32),
        sharex=True,
        sharey="row",
        gridspec_kw=dict(left=0.071, right=0.994, top=0.91, bottom=0.204, wspace=0.11, hspace=0.115),
    )
    for j, col in enumerate(cols):
        axes[0, j].set_title(f"({chr(97 + j)}) {labels[j]}", pad=6.5, fontsize=13.55)
        for r in [0, 1]:
            ax = axes[r, j]
            common(ax)
            if j == 0:
                ax.set_ylabel(["Hold-out coverage", "Relative set size"][r])
            ax.set_xlim(-4, 505)
            ax.set_xticks([1, 101, 200, 300, 400, 500])
            ax.tick_params(axis="x", bottom=bool(r), labelsize=10.35)
            ax.axvline(101, color="#536377", lw=0.85, ls=(0, (1.15, 2.5)), zorder=4)
            if r == 0:
                ax.set_ylim(-2, 102.4)
                ax.set_yticks([0, 20, 40, 60, 80, 100])
                nominal(ax)
            else:
                ax.set_yscale("log")
                ax.set_ylim(2.5, 110)
                ax.set_yticks([3, 5, 10, 20, 50, 100])
                ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(pct)
            a = v[sel, g, :, j, r]
            assert a.min() >= ax.get_ylim()[0] and a.max() <= ax.get_ylim()[1]
            ax.plot(x, a[3:].T, lw=0.36, alpha=0.14, c=col, zorder=2.3)
            for k in [2, 1, 0]:
                (z,) = ax.plot(
                    x,
                    a[k],
                    c=shades[j][k],
                    lw=[0.59, 0.7, 0.65, 0.99][j],
                    alpha=0.91,
                    zorder=5 - k * 0.1,
                )
                if j == 3:
                    z.set_path_effects([pe.withStroke(linewidth=1.52, foreground="white", alpha=0.7)])
        mid = np.mean([axes[1, j].get_position().x0, axes[1, j].get_position().x1])
        fig.legend(
            handles=[Line2D([], [], lw=1.8, c=c) for c in shades[j]],
            labels=["1", "2", "3"],
            loc="center",
            bbox_to_anchor=(mid + 0.034, 0.116),
            frameon=False,
            ncol=3,
            handlelength=1.17,
            columnspacing=0.55,
            handletextpad=0.27,
            fontsize=10.4,
            borderaxespad=0,
        )
        fig.text(mid - 0.028, 0.116, "Trajectory", fontsize=10.5, ha="right", va="center")
    fig.text(0.533, 0.05, "Round", ha="center", va="center", fontsize=13.4)
    export(fig, "tyche-" + tasks[g] + "-paths")


def averages(g):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11.65, 5.73),
        gridspec_kw=dict(top=0.924, bottom=0.14, wspace=0.15, hspace=0.392, left=0.068, right=0.992),
    )
    A = v[:, g, 100:]
    mu = A.mean(0)
    delta = abs(np.diff(A, axis=1)).mean(0)
    lims = [
        [(48, 86), (6.2, 10), (-0.10, 3.86), (-0.04, 1.24)],
        [(54, 86), (11.3, 33.0), (-0.10, 3.75), (-0.10, 5.36)],
    ]
    ticks = [
        [
            [50, 55, 60, 65, 70, 75, 80, 85],
            [6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10],
            [0, 1, 2, 3],
            [0, 0.2, 0.4, 0.6, 0.8, 1, 1.2],
        ],
        [[55, 60, 65, 70, 75, 80, 85], [12, 16, 20, 24, 28, 32], [0, 1, 2, 3], [0, 1, 2, 3, 4, 5]],
    ]
    for i, ax in enumerate(axes.flat):
        y = mu[:, :, i % 2] if i < 2 else delta[:, :, i % 2]
        xx = x[100:] if i < 2 else x[101:]
        common(ax)
        ax.set_xlim(99, 502)
        ax.set_xticks([101, 150, 200, 250, 300, 350, 400, 450, 500])
        ax.set_ylim(lims[g][i])
        ax.set_yticks(ticks[g][i])
        assert y.min() > ax.get_ylim()[0] and y.max() < ax.get_ylim()[1]
        ax.yaxis.set_major_formatter(pct if i < 2 else FuncFormatter(lambda z, _: f"{z:g}"))
        if i == 0:
            nominal(ax)
        ax.set_title(
            [
                "(a) Mean hold-out coverage",
                "(b) Mean relative set size",
                "(c) Mean absolute change in coverage (pp)",
                "(d) Mean absolute change in relative set size (pp)",
            ][i],
            pad=5.5,
        )
        for j in [1, 0, 2, 3]:
            if i < 2:
                ax.plot(
                    xx,
                    y[:, j],
                    color=cols[j],
                    lw=[0.78, 0.74, 0.92, 1.21][j],
                    alpha=[0.91, 0.82, 0.95, 1][j],
                    zorder=5 if j == 3 else 2.4,
                )
            else:
                if j == 1:
                    ax.plot(xx, y[:, j], c=cols[j], lw=0.43, alpha=0.23)
                    ax.plot(
                        xx, y[:, j], color=cols[j], marker="s", ms=1.85, mew=0, alpha=0.75, ls="none"
                    )
                else:
                    ax.plot(
                        xx,
                        y[:, j],
                        color=cols[j],
                        lw=1.16 if j == 3 else 0.81,
                        alpha=1 if j == 3 else 0.86,
                        zorder=5 if j == 3 else 3,
                    )
    fig.legend(
        handles=[Line2D([], [], lw=1.92, color=c, label=m) for c, m in zip(cols, labels)],
        loc="center",
        bbox_to_anchor=(0.53, 0.021),
        ncol=4,
        frameon=False,
        handlelength=1.89,
        handletextpad=0.43,
        columnspacing=1.5,
        fontsize=13,
    )
    fig.text(0.53, 0.071, "Round", fontsize=13.2, ha="center", va="center")
    export(fig, "tyche-" + tasks[g] + "-means")


for g in range(2):
    paths(g)
    averages(g)
