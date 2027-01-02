"""Render the rolling calibration example. Python 3, NumPy and Matplotlib."""

import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from simulate import CUT, N, Q, ends, geometry, stream

HERE = Path.cwd()
OUT = HERE / "output" / "pdf"
SEED = 90202
BLUE = "#2477a6"
BLACK = "#171717"
GOLD = "#d48c32"
RED = "#c45b50"
PURPLE = "#8967ab"
FILL = tuple(0.22 * np.array(to_rgb(BLUE)) + 0.78)
RC = r"\mathcal{C}_n^{\mathsf{RC}}"
FIT = r"\widehat{\mathcal{C}}_i"
XNEW = r"X_{n+1}"
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 9,
        "axes.edgecolor": BLACK,
        "text.color": BLACK,
        "axes.labelcolor": BLACK,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "axes.axisbelow": True,
        "path.simplify": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def check(x, y, u, c, p, s, g, l, h, section):
    lo, hi = ends(x[:-1], c, s)
    a, b = np.diag(lo), np.diag(hi)
    np.testing.assert_allclose(np.minimum(abs(a - y), abs(b - y)), 0, atol=1e-12)
    # Independent direct score calculation. Compare the entire diagram to Eq. (3).
    from simulate import prior, scale

    ys = np.linspace(-2, 2, 401)[None, :]
    for k in range(0, len(g), 64):
        xs = g[k : k + 64, None]
        count = np.zeros((len(xs), ys.size), int)
        for j in range(N):
            pred = prior(xs) + scale(xs) * (c[j, 0] + (2 * xs - 1) * c[j, 1])
            value = abs(ys - pred) / scale(xs)
            count += (value > s[j]) | ((value == s[j]) & (u[-1] >= u[j]))
        inside = (l[k : k + 64, None] < ys) & (ys < h[k : k + 64, None])
        close = (abs(l[k : k + 64, None] - ys) < 1e-12) | (abs(h[k : k + 64, None] - ys) < 1e-12)
        assert np.all((inside == (count < float(CUT))) | close)
    print("Verified", len(g) * ys.size, "grid points,", N, "endpoint identities; test section", section)
    assert x[-1] > 0 and x[-1] < 1
    np.testing.assert_allclose(p, (a + b) / 2)
    return a, b


def draw(seed=SEED, folder=OUT, name="rolling-calibration"):
    folder.mkdir(parents=True, exist_ok=True)
    x, y, u = stream(seed)
    coefs, p, s, g, low, high, section = geometry(x, y, u)
    a, b = check(x, y, u, coefs, p, s, g, low, high, section)
    assert s[-1] == np.median(s)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.55), dpi=150)
    fig.subplots_adjust(left=0.061, right=0.983, bottom=0.283, top=0.865, wspace=0.30)
    titles = ["(a) Historical observations", "(b) Rescaled prediction sets", "(c) Rolling calibration"]
    for k, ax in enumerate(axs):
        ax.set(xlim=(0, 1), ylim=(-2.14, 2.14))
        ax.set_title(titles[k], pad=7)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_yticks([-2, -1, 0, 1, 2])
        ax.set_xlabel(r"$\mathcal{X}$", labelpad=1.8)
        ax.set_ylabel(r"$\mathcal{Y}$", rotation=0, labelpad=4.3, va="center")
        ax.tick_params(length=2.5, pad=2)
        ax.grid(axis="y", alpha=0.13, lw=0.6)
    dot = dict(marker="o", ms=3.25, mfc="white", mec=BLACK, mew=0.8, linestyle="none", zorder=6)
    for ax in axs[:2]:
        ax.plot(x[:-1], y, **dot)
    for i, (xx, yy, pp) in enumerate(zip(x, y, p)):
        above = yy >= pp
        if i == 0:
            above = False
        if i == 4:
            above = True
        axs[0].annotate(
            "$Z_{%d}$" % (i + 1),
            (xx, yy),
            xytext=(-1 if i == 4 else 0, 4.6 if above else -4.6),
            textcoords="offset points",
            ha="center",
            va="bottom" if above else "top",
            fontsize=9,
        )
    ax = axs[1]
    ax.vlines(x[:-1], a, b, lw=1.25, color=BLUE, zorder=3)
    ax.plot(x[:-1], 2 * p - y, ls="none", marker="_", color=BLUE, ms=5, mew=1.15, zorder=4)
    ax.plot(x[:-1], p, ls="none", marker="D", color=GOLD, ms=3.6, mew=0.5, mec="white", zorder=5)
    ax = axs[2]
    lo, hi = ends(g, coefs, s)
    # Trace the ninth historical rule at the same observed score in (b) and (c).
    j = N - 1
    for Y in [lo[:, j], hi[:, j]]:
        for k in (1, 2):
            axs[k].plot(g, Y, lw=0.85, c=PURPLE, ls=(0, (3, 2.2)), alpha=0.94, zorder=2.1)
    axs[1].annotate(
        "$Z_{%d}$" % (j + 1),
        (x[j], y[j]),
        xytext=(-1, 5 if y[j] > p[j] else -5),
        textcoords="offset points",
        ha="center",
        va="bottom" if y[j] > p[j] else "top",
        fontsize=9,
    )
    for j0 in range(N):
        if j == j0:
            continue
        for Y in [lo[:, j0], hi[:, j0]]:
            ax.plot(g, Y, lw=0.42, c=BLUE, alpha=0.225, zorder=1.9)
    ax.fill_between(g, low, high, color=FILL, lw=0, zorder=1.8)
    ax.plot(g, low, lw=1.15, color=BLUE, zorder=2.2)
    ax.plot(g, high, lw=1.15, color=BLUE, zorder=2.2)
    test = x[-1]
    l, r, left, right = section
    assert left and right, "Capped test interval depicts two included endpoints."
    ax.plot([test, test], [ax.get_ylim()[0], l], c=RED, ls=(0, (3, 2)), lw=0.85)
    ax.plot([test, test], [l, r], lw=2.15, color=RED, solid_capstyle="butt", zorder=5)
    ax.plot([test, test], [l, r], marker="_", ms=6, mew=1.5, ls="none", color=RED, zorder=6)
    ax.set_xticks([0, 0.5, test, 1], ["0", "0.5", r"$X_{n+1}$", "1"])
    ax.get_xticklabels()[2].set_color(RED)
    ax.get_xticklabels()[2].set_fontsize(9)
    ax.xaxis.get_major_ticks()[2].tick1line.set_color(RED)
    obs = Line2D([], [], **dot, label=r"$Z_i$")
    point = Line2D([], [], marker="D", ms=3.6, color=GOLD, lw=0, label=r"$\widehat{Y}_i$")
    band = Line2D([], [], color=BLUE, lw=1.25, label="$" + FIT + r"(X_i;s_i(Z_i))$")
    field = Patch(facecolor=FILL, edgecolor=BLUE, lw=0.8, label="$" + RC + "$")
    slice_ = Line2D([], [], color=RED, lw=2.15, label="$" + RC + "(" + XNEW + ")$")
    leg = fig.legend(
        handles=[
            obs,
            point,
            band,
            Line2D(
                [],
                [],
                c=PURPLE,
                ls=(0, (3, 2.2)),
                lw=0.85,
                alpha=0.94,
                label="$" + FIT.replace("_i", "_" + str(j + 1)) + "(x;s_%d(Z_%d))$" % (j + 1, j + 1),
            ),
            field,
            slice_,
        ],
        loc="lower center",
        bbox_to_anchor=(0.505, 0.008),
        frameon=False,
        ncol=6,
        fontsize=9,
        handlelength=1.45,
        columnspacing=1.8,
        handletextpad=0.48,
        borderaxespad=0.0,
    )
    fig.canvas.draw()
    bb = leg.get_window_extent().transformed(fig.transFigure.inverted())
    assert 0 <= bb.x0 < bb.x1 <= 1 and 0 <= bb.y0 < bb.y1 <= 1
    for ax in axs:
        box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        assert 0 <= box.x0 < box.x1 <= 1 and bb.y1 < box.y0 < box.y1 <= 1
    for ext in ["pdf", "png"]:
        fig.savefig(folder / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    if folder == OUT:
        with (HERE / "simulated-points.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "i",
                    "x_i",
                    "y_i",
                    "yhat_i",
                    "s_i(Z_i)",
                    "lower_at_x_i",
                    "upper_at_x_i",
                    "lower_at_test",
                    "upper_at_test",
                    "tie_mark",
                ]
            )
            L, H = ends(x[-1], coefs, s)
            for j in range(N):
                writer.writerow([j + 1, x[j], y[j], p[j], s[j], a[j], b[j], L[j], H[j], u[j]])
            writer.writerow([N + 1, x[-1], "", "", "", "", "", "", "", u[-1]])
        for value in (1.1, 1.2):
            inside = np.flatnonzero((L < value) & (value < H)) + 1
            print("Test value", value, "in historical rules", inside)
        print(
            "Test point",
            x[-1],
            "lower, upper from models",
            np.argsort(L)[Q - 1] + 1,
            np.argsort(H)[-Q] + 1,
        )


if __name__ == "__main__":
    draw()
