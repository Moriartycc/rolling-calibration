from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import sys

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

out = Path.cwd()
refresh = int(sys.argv[1])
idx = [1, 10].index(refresh)
labels = ["Model predictions", "Split (20%)", "Split (50%)", "ACI", "Rolling calibration"]
show = list(range(5))
ind = [0, 4, 5, 2, 1]
agg = np.load(Path(__file__).resolve().parents[1] / "data" / "stats.npz")
paths = agg["paths"][:, idx][:, :, ind, :]
mean = agg["means"][idx][:, ind, :]
assert paths.shape == (30, 200, 5, 2) and np.isfinite(paths).all()

colors = ["#376BA7", "#7252A5", "#B34B80", "#007E73", "#B94E23"]
shades = [
    ["#163B68", "#2F73B4", "#56A8E4"],
    ["#3F2677", "#7953BA", "#B291E7"],
    ["#772452", "#B94584", "#EE8AAF"],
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
        "font.size": 10,
        "axes.labelsize": 13.3,
        "axes.titlesize": 13.75,
        "xtick.labelsize": 11.4,
        "ytick.labelsize": 11.4,
        "legend.fontsize": 9.4,
        "axes.linewidth": 0.72,
        "xtick.major.width": 0.72,
        "ytick.major.width": 0.72,
        "axes.axisbelow": True,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "path.simplify": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)
# Feedback round 1 uses the initialization prompt only.
x = np.arange(1, len(mean) + 1)
assert (x[0], x[100], x[-1]) == (1, 101, 200)
window_start = 101
horizon = 200
ticks = [1, 50, window_start, 150, horizon]


def style(a, r, multi):
    a.set_xlim(-0.5, horizon + 1.5)
    a.set_xticks(ticks)
    a.tick_params(length=2.75, pad=2.4, top=False)
    if r == 0:
        a.set_ylim((-0.025, 1.024) if multi else (0.475, 1.024))
        a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1] if multi else [0.5, 0.6, 0.7, 0.8, 0.9, 1])
        a.yaxis.set_major_formatter(FuncFormatter(lambda z, pos: f"{z:.0%}"))
    else:
        a.set_ylim((-0.2, 10.23) if multi else (2.75, 10.25))
        a.set_yticks([0, 2, 4, 6, 8, 10] if multi else [3, 4, 5, 6, 7, 8, 9, 10])
    a.grid(axis="y", lw=0.46, color="#dee3e9")
    a.axvline(window_start, color="#606a77", lw=0.86, ls=(0, (1.15, 2.5)), zorder=2)
    if r == 0:
        a.axhline(0.8, ls=(0, (4.2, 2.6)), color="#333D49", lw=0.86, zorder=2.9)


def export(fig, name, pdf):
    fig.canvas.draw()
    fig.savefig(out / (name + ".png"), bbox_inches="tight", pad_inches=0.079, dpi=163)
    fig.savefig(out / (name + ".pdf"), bbox_inches="tight", pad_inches=0.079, dpi=350)
    plt.close(fig)


def plot_sample(pdf):
    n = len(show)
    width = 11.45 if n == 5 else 9.7
    fig, ax = plt.subplots(
        2,
        n,
        figsize=(width, 4.65),
        sharex="col",
        sharey="row",
        gridspec_kw=dict(
            left=0.061 if n == 5 else 0.071,
            right=0.988,
            top=0.909,
            bottom=0.242,
            hspace=0.112,
            wspace=0.142 if n == 5 else 0.096,
        ),
    )
    for c, m in enumerate(show):
        ax[0, c].set_title("(" + chr(97 + c) + ") " + labels[m], pad=7.5)
        for r in (0, 1):
            a = ax[r, c]
            style(a, r, True)
            a.tick_params(labelleft=c == 0, bottom=r == 1)
            if c == 0:
                a.set_ylabel(["Hold-out coverage", "Set size"][r], labelpad=3)
            if np.isnan(paths[:, :, m, :]).all():
                a.grid(False)
                for l in a.lines:
                    l.set_visible(False)
                a.set_facecolor("#f5f6f8")
                a.text(
                    0.5,
                    0.52,
                    "Individual paths\npending",
                    transform=a.transAxes,
                    ha="center",
                    va="center",
                    fontsize=14.35,
                    linespacing=1.38,
                    color="#656f7c",
                )
                continue
            v = paths[:, :, m, r]
            traces = a.plot(x, v[3:].T, lw=0.43, alpha=0.245, color=colors[m], zorder=2.2)
            for i in [2, 1, 0]:
                (l,) = a.plot(
                    x,
                    v[i],
                    lw=1.06 if n == 5 else 1.13,
                    c=shades[m][i],
                    zorder=5 - i * 0.2,
                    path_effects=[
                        patheffects.withStroke(linewidth=1.77, foreground="white", alpha=0.82)
                    ],
                )
                traces.insert(0, l)
            np.testing.assert_array_equal(np.stack([z.get_ydata() for z in traces]), v)
            assert a.get_ylim()[0] <= v.min() and a.get_ylim()[1] >= v.max()
        pos = ax[1, c].get_position()
        mid = (pos.x0 + pos.x1) / 2
        if np.isnan(paths[:, :, m, :]).all():
            continue
        leg = fig.legend(
            handles=[Line2D([], [], lw=1.68, c=clr) for clr in shades[m]],
            labels=["1", "2", "3"],
            loc="center",
            bbox_to_anchor=(mid + (0.037 if n == 3 else 0.033), 0.116),
            frameon=False,
            ncol=3,
            handlelength=1.13,
            columnspacing=0.54,
            handletextpad=0.29,
            fontsize=11.45,
            borderaxespad=0,
        )
        fig.text(
            mid - (0.031 if n == 3 else 0.025),
            0.116,
            "Trajectory",
            fontsize=11.6,
            ha="right",
            va="center",
        )
    fig.text(0.526, 0.043, "Round", ha="center", va="center", fontsize=13.5)
    export(fig, f"ml-paths-{refresh}", pdf)


plot_sample(None)
