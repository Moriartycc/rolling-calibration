"""Full and local rolling calibration by movie group."""

import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


ink = "#1b2028"
rc = "#b8491d"
gcol = "#265f9e"
green = "#008674"
purp = "#80529f"
gridcol = "#dce1e7"
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "pdf.fonttype": 42,
        "pdf.compression": 8,
        "axes.edgecolor": ink,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "font.size": 10.1,
        "axes.labelsize": 10.6,
        "axes.titlesize": 11.1,
        "xtick.labelsize": 9.4,
        "ytick.labelsize": 9.4,
        "legend.fontsize": 10.2,
        "axes.linewidth": 0.71,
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


def export(fig, stem, pdf):
    fig.canvas.draw()
    for fmt in ["png", "pdf"]:
        fig.savefig(
            stem + "." + fmt, bbox_inches="tight", pad_inches=0.088, dpi=160 if fmt == "png" else 350
        )
    pdf.savefig(fig, bbox_inches="tight", pad_inches=0.088, dpi=350)
    plt.close(fig)


methods_text = [
    "Full rolling calibration",
    "Group membership",
    r"Gaussian RBF kernel, $h=0.15$",
    r"Gaussian RBF kernel, $h=0.25$",
]
localcols = [rc, gcol, green, purp]
markers = ["o", "D", "^", "s"]
cases = ["Low", "High"]
arr = np.load(Path(__file__).resolve().parents[1] / "data" / "local.npz")["groups"]
computed = {(1, g, m): arr[m, i] for i, g in enumerate(cases) for m in [0, 1]}


def locallegend(fig, n=2, place=(0.5, 0.06), fs=12.7, lines=False):
    handles = [
        Line2D(
            [],
            [],
            color=localcols[m],
            marker=markers[m] if not lines else None,
            ls=("-" if lines or n == 4 else "none"),
            lw=1.52,
            ms=6.3 if n == 2 else 5.2,
            mec="white",
            mew=0.41,
            label=methods_text[m],
        )
        for m in range(n)
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=place,
        ncol=n,
        frameon=False,
        handlelength=1.8 if (lines or n == 4) else 1.1,
        handletextpad=0.5,
        columnspacing=2.0,
        fontsize=fs,
    )


def summary(pdf, h=1):
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.5, 2.22),
        gridspec_kw=dict(left=0.146, right=0.993, bottom=0.351, top=0.784, wspace=0.167),
    )
    for j, a in enumerate(axes):
        a.set_ylim(-0.45, 1.47)
        a.set_yticks([1, 0], ["Low disagreement", "High disagreement"] if not j else ["", ""])
        a.tick_params(axis="y", length=0, pad=10, labelsize=12.5)
        a.tick_params(axis="x", length=2.8, pad=3.1, labelsize=11.65)
        a.spines["left"].set_visible(False)
        a.set_title(["Hold-out coverage", "Mean set size (rating levels)"][j], pad=7, fontsize=13.8)
        if j == 0:
            a.set_xlim(75.35, 87.8)
            a.set_xticks([76, 78, 80, 82, 84, 86])
            a.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:.0f}%"))
            a.axvline(80, color="#353c4b", ls=(0, (3, 2.9)), lw=0.95, zorder=2)
        else:
            a.set_xlim(4.53, 5.99)
            a.set_xticks(np.arange(4.6, 5.99, 0.2))
        a.grid(axis="x", color=gridcol, lw=0.5)
        for i, g in enumerate(cases):
            y = 1 - i
            xs = [computed[h, g, m][:, j].mean() for m in (0, 1)]
            a.plot(xs, [y, y], lw=1.85, color="#a2adbb", zorder=2)
            for m, v in enumerate(xs):
                a.plot(
                    [v],
                    [y],
                    marker=markers[m],
                    ms=7.3 if m == 0 else 6.55,
                    mfc=localcols[m],
                    mec="white",
                    mew=0.65,
                    zorder=4,
                )
                side = 1 if v > xs[1 - m] else -1
                a.annotate(
                    f"{v:.2f}" + ("%" if j == 0 else ""),
                    (v, y),
                    xytext=(side * 6.6, 0),
                    textcoords="offset points",
                    ha="left" if side == 1 else "right",
                    va="center",
                    fontsize=12.7,
                    color=localcols[m],
                    bbox=dict(pad=0.42, facecolor="white", lw=0),
                    zorder=3,
                )
    locallegend(fig, place=(0.554, 0.044), fs=12.7)
    export(fig, "ml-local-groups", pdf)


with PdfPages("group-detail.pdf") as pdf:
    summary(pdf)
