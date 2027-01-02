from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import FuncFormatter

agg = np.load(Path(__file__).resolve().parents[1] / "data" / "stats.npz")
rawnames = ["Native", "Split 20%", "Split 50%", "ACI", "Rolling calibration"]
labels = ["Model predictions", "Split (20%)", "Split (50%)", "ACI", "Rolling calibration"]
cols = ["#376BA7", "#7252A5", "#B34B80", "#007E73", "#B94E23"]
patterns = ["solid", (0, (4, 1.45)), (0, (1.55, 1.21)), "solid", "solid"]
marks = ["o", "s", "D", "o", "o"]
widths = [1.18, 1.09, 1.13, 1.21, 1.4]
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


def arrays(r):
    ii = [1, 10].index(r)
    jj = [list(agg["methods"]).index(a) for a in rawnames]
    m = agg["means"][ii][:, jj, :]
    d = agg["changes"][ii][:, jj, :] * [100.0, 1.0]
    x = np.arange(1, 201)
    assert np.all(d >= np.abs(np.diff(m, axis=0)) * [100.0, 1.0] - 1e-9)

    return [(x, m[:, :, 0] * 100), (x, m[:, :, 1]), (x[1:], d[:, :, 0]), (x[1:], d[:, :, 1])]


head = [
    "(a) Mean hold-out coverage",
    "(b) Mean set size",
    "(c) Mean absolute change in coverage (pp)",
    "(d) Mean absolute change in set size",
]


def draw(a, x, y, idx, sc, detail=False, compact=False, side=True, show_ticks=True):
    if detail:
        y = y[x >= 101]
        x = x[x >= 101]
    yl, yt = sc
    if detail:
        assert np.min(y) >= yl[0] and np.max(y) <= yl[1]
    else:
        assert np.min(y) >= yl[0]
        assert np.all(y[x >= 8] <= yl[1])
    a.set_xlim((100, 201) if detail else (-0.5, 201.5))
    a.set_ylim(yl)
    a.set_xticks([101, 150, 200] if detail else [1, 50, 101, 150, 200])
    a.set_yticks(yt)
    a.yaxis.set_major_formatter(FuncFormatter(lambda z, p: f"{z:g}" + ("%" if idx == 0 else "")))
    if detail and side:
        a.yaxis.tick_right()
    a.tick_params(length=2.25, pad=2.1, labelsize=10.75 if detail else 11.5, axis="both")
    a.tick_params(axis="x", labelbottom=show_ticks, bottom=show_ticks)
    if detail:
        for z in a.spines.values():
            z.set_visible(True)
            z.set_color("#8797aa")
            z.set_linewidth(0.64)
        a.set_facecolor("#f6f9fd")
    a.grid(axis="y", lw=0.45, color="#d5dde6")
    if idx == 0:
        a.axhline(80, c="#333d49", ls=(0, (4.1, 2.5)), lw=0.86, zorder=2.9)
    for j, col in enumerate(cols):
        if idx < 2:
            (ln,) = a.plot(
                x, y[:, j], color=col, ls=patterns[j], lw=1.05 if detail else 1.35, zorder=3 + j * 0.1
            )
        else:
            # Use a light connecting line for the rapidly alternating split-CP values.
            style = dict(
                ls=patterns[j],
                color=col,
                lw=0.65 if j in (1, 2) else 0.93,
                marker=marks[j],
                ms=1.92 if detail else 1.63,
                mew=0,
                markerfacecolor=col,
                zorder=3 + j * 0.1,
            )
            style["color"] = mpl.colors.to_rgba(col, 0.41 if j in (1, 2) else 0.84)
            (ln,) = a.plot(x, y[:, j], **style)
        np.testing.assert_array_equal(ln.get_ydata(), y[:, j])
        assert max(ln.get_xdata()) <= 200


def decorate(fig, w, h):
    handles = [
        Line2D(
            [],
            [],
            ls=patterns[i],
            marker=marks[i],
            markersize=3.9,
            markeredgewidth=0,
            color=cols[i],
            lw=1.68,
            label=m,
        )
        for i, m in enumerate(labels)
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 10 / h),
        ncol=5,
        frameon=False,
        handlelength=1.8,
        handletextpad=0.41,
        columnspacing=1.55,
        fontsize=13.1,
        borderaxespad=0,
        borderpad=0,
    )
    fig.text(0.5, 29 / h, "Round", fontsize=13.2, ha="center", va="center")


def panel_figure(r, vals):
    w = 814
    h = 437
    fig = plt.figure(figsize=(w / 72, h / 72), dpi=144)
    base = [
        ((38, 103.0), [40, 50, 60, 70, 80, 90, 100]),
        ((2.78, 6.74), [3, 4, 5, 6]),
        ((-0.52, 13.4), [0, 3, 6, 9, 12]),
        ((-0.05, 1.58), [0, 0.4, 0.8, 1.2]),
    ]
    late = [((70.55, 84.65), [72, 76, 80, 84]), ((3.60, 5.37), [3.8, 4.4, 5])]
    late += (
        [((-0.16, 4.15), [0, 2, 4]), ((-0.018, 0.432), [0, 0.2, 0.4])]
        if r == 1
        else [((-0.2, 5.53), [0, 2, 4]), ((-0.024, 0.63), [0, 0.3, 0.6])]
    )
    for i in range(4):
        row = i // 2
        bottom = [246, 53][row]
        ht = 166 if row == 0 else 154

        left = [39, 444][i % 2]
        aw = 355
        fraction = [1, 0.797, 0.736, 0.736][i]
        a = fig.add_axes([left / w, bottom / h, aw / w, ht * fraction / h])
        xx, yy = vals[i]
        draw(a, xx, yy, i, base[i], show_ticks=True)
        y1, y2 = late[i][0]
        if i:
            upper = [None, ((9.4, 10.27), [10]), ((14.3, 54), [20, 50]), ((4.03, 7.5), [5, 7])][i]
            ends = upper[0]
            assert np.max(yy) <= ends[1] and ((yy <= base[i][0][1]) | (yy >= ends[0])).all()
            # True y-axis break. Each main line is rendered again above the break.
            gap = 0.046
            top = a.inset_axes([0, 1 + gap / fraction, 1, (1 - fraction - gap) / fraction], zorder=1)
            top.set_ylim(ends)
            top.set_xlim(a.get_xlim())
            top.set_yticks(upper[1])
            top.grid(axis="y", lw=0.45, color="#d5dde6")
            top.tick_params(length=2.25, pad=2.1, labelsize=11.5, axis="both")
            top.tick_params(axis="x", bottom=False, labelbottom=False)
            top.spines["bottom"].set_visible(False)
            for ln in a.lines[-5:]:
                (newln,) = top.plot(ln.get_xdata(), ln.get_ydata())
                newln.update_from(ln)
                newln.set_transform(top.transData)
                newln.set_clip_path(top.patch)
            for where, ax in [(1, a), (0, top)]:
                ax.plot(
                    [0],
                    [where],
                    marker=[(-1, -0.48), (1, 0.48)],
                    markersize=6,
                    markeredgecolor=ink,
                    mew=0.85,
                    transform=ax.transAxes,
                    ls="none",
                    clip_on=False,
                )
        box = (
            [0.35, 0.12, 0.61, 0.335]
            if i == 0
            else ([0.35, 0.574, 0.61, 0.312] if i == 1 else [0.35, 0.46, 0.61, 0.422])
        )
        box[1] /= fraction
        box[3] /= fraction
        b = a.inset_axes(box, zorder=8)
        draw(b, xx, yy, i, late[i], True, False, False, True)
        b.set_xticks([101, 150, 200])
        if i != 0:
            b.xaxis.tick_top()
        assert all(min(l.get_xdata()) >= 101 and max(l.get_xdata()) <= 200 for l in b.lines[-5:])
        b.tick_params(axis="x", labelsize=11.05, direction="out", pad=1.6, length=2.1)
        b.tick_params(axis="y", labelsize=11.15, pad=2.3)
        for tl in b.get_yticklabels() + b.get_xticklabels():
            tl.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.78))
        a.add_patch(Rectangle((101, y1), 99, y2 - y1, facecolor="#e7eef7", edgecolor="none", zorder=0))
        a.add_patch(
            Rectangle((101, y1), 99, y2 - y1, facecolor="none", edgecolor="#7c8fa6", lw=0.72, zorder=5)
        )
        for k, xv in enumerate([101, 200]):
            fig.add_artist(
                ConnectionPatch(
                    xyA=(xv, y1 if i == 0 else y2),
                    coordsA=a.transData,
                    xyB=(k, 1 if i == 0 else 0),
                    coordsB=b.transAxes,
                    color="#7c8fa6",
                    lw=0.67,
                    zorder=0.9,
                )
            )
        a.set_title(head[i], fontsize=14.15, pad=6.25, y=1 / fraction)
    decorate(fig, w, h)
    return fig


if __name__ == "__main__":
    for r in (1, 10):
        arrays_for_r = arrays(r)
        assert (arrays_for_r[2][0] == np.arange(2, 201)).all()
        print(
            r,
            "changes between consecutive rounds 101-200",
            np.round([a[x > 101].mean(axis=0) for x, a in arrays_for_r[2:]], 3),
        )
        fig = panel_figure(r, arrays_for_r)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for pane in fig.axes:
            bounds = pane.get_tightbbox(renderer)
            assert bounds.x0 >= 0 and bounds.x1 <= fig.bbox.x1 and bounds.y1 <= fig.bbox.y1
            assert len(pane.child_axes) in (1, 2)
            z = pane.child_axes[-1]
            assert pane.bbox.contains(*z.bbox.min) and z.bbox.xmax <= pane.bbox.xmax
            for line, subl in zip([l for l in pane.lines if len(l.get_xdata()) > 10], z.lines[-5:]):
                xx = line.get_xdata()
                np.testing.assert_array_equal(xx[xx >= 101], subl.get_xdata())
                np.testing.assert_array_equal(line.get_ydata()[xx >= 101], subl.get_ydata())
        for i, ax in enumerate(fig.axes):
            xx, yy = arrays_for_r[i]
            lower = ax.get_ylim()
            if i:
                up = ax.child_axes[0].get_ylim()
                assert ((yy <= lower[1]) | (yy >= up[0])).all() and yy.max() < up[1]
                assert yy[xx >= 8].max() < lower[1]
            else:
                assert yy.max() <= lower[1]
            assert lower[0] < yy.min()
            # Check actual markers against the position of the inset and its tick labels.
            inner = ax.child_axes[-1]
            bounds = inner.get_tightbbox(renderer)
            for j in range(yy.shape[1]):
                coords = ax.transData.transform(np.stack((xx, yy[:, j]), axis=1))
                assert not any(bounds.contains(x, y) for x, y in coords), (i, j)
        for kind in ("pdf", "png"):
            fig.savefig(f"ml-means-{r}." + kind, dpi=115)
        plt.close(fig)
