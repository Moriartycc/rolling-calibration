from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

hs = np.arange(2, 13) / 40
arr = np.load(Path(__file__).resolve().parents[1] / "data" / "local.npz")
sd = arr["sd"]
counts = arr["wt"]
V = arr["V"]


def localmean(V):
    xx = np.arange(700, 1301, 2) / 1000.0
    w = np.exp(-0.5 * ((sd[None, :] - xx[:, None]) / 0.025) ** 2) * counts
    den = w.sum(1)
    eff = den**2 / (w * w).sum(1)
    assert min(eff) > 30
    w /= den[:, None]
    return xx, np.stack([w @ v for v in V]), den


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


def export(fig, stem):
    fig.canvas.draw()
    for fmt in ["png", "pdf"]:
        fig.savefig(
            stem + "." + fmt, bbox_inches="tight", pad_inches=0.088, dpi=160 if fmt == "png" else 350
        )
    plt.close(fig)


cm = LinearSegmentedColormap.from_list(
    "hs", ["#4eafa0", "#00877f", "#197393", "#395a9e", "#6642a0", "#53205f"]
)
cols = [to_hex(cm(i / 10)) for i in range(11)]


def trends(V, stem):
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.45, 3.58),
        gridspec_kw=dict(left=0.06, right=0.982, bottom=0.31, top=0.897, wspace=0.16),
    )
    xx, vals, den = localmean(V)
    np.testing.assert_allclose(vals[1:], localmean(V[1:])[1], rtol=0, atol=1e-10)
    for j, b in enumerate(axes):
        b.set_title(
            ["Smoothed hold-out coverage", "Smoothed mean set size (rating levels)"][j],
            fontsize=14.1,
            pad=7.4,
        )
        b.tick_params(length=2.55, pad=2.4, labelsize=11.9)
        b.grid(axis="y", lw=0.45, color="#dfe4ea")
        if not j:
            b.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}%"))
            b.axhline(80, color="#2f3641", lw=0.84, ls=(0, (4.3, 3.0)), zorder=2.5)
        for i in [0, 1, 2, 3, 5, 6, 7, 9, 10, 4, 8]:
            b.plot(
                xx,
                vals[i + 1, :, j],
                lw=1.64 if i in (4, 8) else 1.06,
                color=cols[i],
                zorder=4,
                marker="^" if i == 4 else "D" if i == 8 else None,
                markevery=[25, 125, 225, 285],
                mec="white",
                mew=0.4,
                ms=5.15 if i == 4 else 4.75,
            )
        b.plot(
            xx,
            vals[0, :, j],
            lw=1.65,
            color=rc,
            marker="o",
            markevery=[25, 125, 225, 285],
            ms=5.1,
            mec="white",
            mew=0.55,
            zorder=5,
        )
        b.set_xlim(0.7, 1.3)
        b.set_xticks(np.arange(0.7, 1.31, 0.1))
        b.set_ylim((70, 92.5) if j == 0 else (4.53, 7.65))
        b.set_yticks([70, 75, 80, 85, 90] if j == 0 else [5, 5.5, 6, 6.5, 7, 7.5])
        assert b.get_ylim()[0] < vals[:, :, j].min() and vals[:, :, j].max() < b.get_ylim()[1]
    fig.text(
        0.522,
        0.168,
        "Standard deviation of external ratings (stars)",
        ha="center",
        va="center",
        fontsize=13.8,
    )
    full = Line2D(
        [],
        [],
        lw=1.65,
        color=rc,
        marker="o",
        ms=5.1,
        mec="white",
        mew=0.5,
        label="Full rolling calibration",
    )
    fig.legend(
        handles=[full],
        loc="center",
        bbox_to_anchor=(0.201, 0.061),
        frameon=False,
        handletextpad=0.52,
        handlelength=2.05,
        fontsize=13.0,
        borderaxespad=0,
        borderpad=0,
    )
    fig.text(0.602, 0.061, r"Gaussian RBF kernel bandwidth $h$", ha="right", va="center", fontsize=13.0)
    bar = fig.add_axes([0.62, 0.059, 0.286, 0.036])
    cmap = mpl.colors.ListedColormap(cols)
    edges = np.linspace(0.0375, 0.3125, len(hs) + 1)
    norm = mpl.colors.BoundaryNorm(edges, cmap.N)
    cb = mpl.colorbar.ColorbarBase(
        bar,
        cmap=cmap,
        norm=norm,
        boundaries=edges,
        orientation="horizontal",
        ticks=hs[::2],
        format="%.2f",
    )
    cb.outline.set_visible(False)
    bar.tick_params(axis="x", length=2.1, pad=1.8, width=0.54, labelsize=11.7)
    for i, marker in [(4, "^"), (8, "D")]:
        bar.plot(
            hs[i],
            0.5,
            ls="none",
            marker=marker,
            ms=5.25 if i == 4 else 4.6,
            mfc=cols[i],
            mec="white",
            mew=0.83,
            zorder=5,
        )
    export(fig, stem)


if __name__ == "__main__":
    trends(V, "ml-local-gaussian")
