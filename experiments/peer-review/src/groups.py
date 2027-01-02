import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

D = Path(__file__).resolve().parents[1] / "data"
out = Path.cwd()
p = np.load(D / "group-trajectories.npz")
ref = np.load(D / "paired-holdout.npz")
z = p["values"]
assert z.shape == (100, 2, 490, 2, 2, 2) and np.isfinite(z).all()
assert (p["trials"] == ref["trials"]).all() and (p["arms"] == ref["arms"]).all()
assert np.all(p["counts"].sum(1) == 150) and list(p["methods"]) == [
    "Full rolling calibration",
    "Group membership",
]
np.testing.assert_allclose(
    (z[:, :, :, 0] * p["counts"][:, None, None, :, None]).sum(3) / 150,
    ref["values"][:, :, :, 1],
    atol=2e-14,
    rtol=0,
)
a = z[:, :, 100:].mean(axis=(0, 2)).transpose(0, 2, 1, 3) * [100, 1]
gaps = np.diff(z[:, :, 100:, :, :, 0], axis=-1)[..., 0] * 100
print("signed, absolute", gaps.mean(axis=(0, 2)), abs(gaps).mean(axis=(0, 2)))
for r in csv.DictReader(open(D / "groups.csv")):
    i, j, k = (
        ["Full manuscript", "Abstract only"].index(r["input"]),
        list(p["groups"]).index(r["group"]),
        list(p["methods"]).index(r["method"]),
    )
    np.testing.assert_allclose(
        a[i, j, k], [100 * float(r["coverage"]), float(r["size"])], atol=1e-10, rtol=0
    )
ink = "#1b2028"
colors = ["#b8491d", "#265f9e"]
grid = "#dce1e7"
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "pdf.fonttype": 42,
        "pdf.compression": 8,
        "axes.edgecolor": ink,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.linewidth": 0.71,
        "xtick.major.width": 0.72,
        "axes.axisbelow": True,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)
fig = plt.figure(figsize=(11.9, 3.43))
L = [0.253, 0.647]
w = 0.345
b = 0.24
h = 0.635
ys = [3.43, 2.43, 1.02, 0.02]
yl = (-0.43, 3.88)
fY = lambda y: b + h * (y - yl[0]) / (yl[1] - yl[0])
for i, name in enumerate(["Full manuscript", "Abstract only"]):
    fig.text(
        0.01,
        fY((ys[2 * i] + ys[2 * i + 1]) * 0.5),
        name,
        fontsize=12.75,
        ha="left",
        va="center",
        color="#152236",
    )
    for j, key in enumerate(["Keyword match", "Other papers"]):
        fig.text(0.242, fY(ys[2 * i + j]), key, fontsize=12, ha="right", va="center")
fig.add_artist(Line2D([0.01, 0.99], [fY(1.725)] * 2, transform=fig.transFigure, c="#b1bdcb", lw=0.64))
for m in range(2):
    ax = fig.add_axes([L[m], b, w, h])
    ax.set_title(
        ["(a) Hold-out coverage", "(b) Mean set size (rating levels)"][m], fontsize=14.2, pad=9
    )
    ax.set_ylim(yl)
    ax.set_yticks([])
    if m == 0:
        ax.axvline(80, color="#394459", lw=0.9, ls=(0, (4, 3)))
        ax.set_xlim(78.45, 84.59)
        ax.set_xticks(np.arange(79, 85))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:.0f}%"))
    else:
        ax.set_xlim(2.996, 3.997)
        ax.set_xticks(np.arange(3.1, 3.999, 0.2))
    ax.grid(axis="x", lw=0.54, color=grid)
    ax.tick_params(axis="x", length=2.85, pad=3.5, labelsize=11.8)
    for i in range(2):
        for j in range(2):
            y = ys[i * 2 + j]
            xs = a[i, j, :, m]
            y0, y1 = (y + 0.105, y - 0.105) if abs(xs[1] - xs[0]) < [0.20, 0.03][m] else (y, y)
            ax.plot(xs, [y0, y1], lw=1.95, color="#a2adbb", zorder=2)
            for k, val in enumerate(xs):
                side = 1 if val > xs[1 - k] else -1
                yp = [y0, y1][k]
                ax.plot(
                    [val],
                    [yp],
                    marker=["o", "D"][k],
                    ms=[7.65, 6.85][k],
                    mfc=colors[k],
                    mec="white",
                    mew=0.7,
                    zorder=5,
                )
                ax.annotate(
                    f"{val:.2f}" + ("%" if m == 0 else ""),
                    (val, yp),
                    xytext=(side * 6.6, 0),
                    textcoords="offset points",
                    ha="left" if side == 1 else "right",
                    va="center",
                    fontsize=12.45,
                    color=colors[k],
                    bbox=dict(pad=0.43, facecolor="white", lw=0),
                    zorder=4,
                )
handles = [
    Line2D(
        [],
        [],
        color=colors[k],
        marker=["o", "D"][k],
        ls="none",
        ms=7.45 if k == 0 else 6.65,
        mec="white",
        mew=0.41,
        label=label,
    )
    for k, label in enumerate(["Full rolling calibration", "Group membership"])
]
fig.legend(
    handles=handles,
    loc="center",
    bbox_to_anchor=(0.506, 0.046),
    ncol=2,
    frameon=False,
    handlelength=1.1,
    handletextpad=0.48,
    columnspacing=2.0,
    fontsize=13,
)
for fmt in ["pdf", "png"]:
    fig.savefig(out / ("reviewer-groups." + fmt), dpi=147, bbox_inches="tight", pad_inches=0.08)
