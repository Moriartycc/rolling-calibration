"""MovieLens step-size sensitivity over rounds 101–200."""

import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def stats(r):
    return np.array([float(r[k]) for k in ("coverage", "size", "change_pp", "change_size")])


raw = read(Path(__file__).resolve().parents[1] / "data/aci-grid.csv")
assert all(int(r["last"]) == 200 and int(r["orders"]) == 12500 for r in raw)
grid = {
    (int(r["refresh"]), int(r["first"]), float(r["eta0"]), float(r["decay"])): stats(r) for r in raw
}
assert len(grid) == 4 * 2461
eta = np.array(sorted({x[2] for x in grid if x[2] > 0}))
rho = np.array(sorted({x[3] for x in grid}))
assert len(eta) == 60 and len(rho) == 41
baseRC = {}
agg = np.load(Path(__file__).resolve().parents[1] / "data" / "stats.npz")
for k, refresh in enumerate([1, 10]):
    for first in [1, 101]:

        def avg(m):
            return np.r_[
                agg["means"][k, first - 1 :, m].mean(0),
                agg["changes"][k, first - 1 :, m].mean(0) * [100, 1],
            ]

        baseRC[refresh, first] = avg(1)
        if (refresh, first, 0.005, 0.0) in grid:
            np.testing.assert_allclose(avg(2), grid[refresh, first, 0.005, 0.0], rtol=0, atol=1e-10)
        a = np.stack([v for x, v in grid.items() if x[:2] == (refresh, first)])
        print(refresh, first, a.min(0)[-2:], avg(1)[-2:])
        if first == 101:
            assert (a.min(0)[-2:] > avg(1)[-2:]).all()

rows = []
for key, b in baseRC.items():
    for j, metric in [(2, "Coverage, pp"), (3, "Set size")]:
        for which, condition in [
            ("All positive", lambda e, r: e > 0),
            ("Fixed positive", lambda e, r: e > 0 and r == 0),
            ("Decaying", lambda e, r: r > 0),
            ("Zero", lambda e, r: e == 0),
        ]:
            g = {k[2:]: v for k, v in grid.items() if k[:2] == key and condition(*k[2:])}
            p = min(g, key=lambda k: g[k][j])
            q = g[p]
            rows.append(
                dict(
                    prompt_every=key[0],
                    first=key[1],
                    last=200,
                    metric=metric,
                    settings=which,
                    count=len(g),
                    minimum=q[j],
                    RC=b[j],
                    ratio=q[j] / b[j],
                    eta0=p[0],
                    rho=p[1],
                    coverage=q[0],
                    size=q[1],
                    n_at_or_below_RC=sum(v[j] <= b[j] for v in g.values()),
                )
            )
assert len(rows) == 32
write("aci-minima.csv", rows)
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
        "axes.titlesize": 13.65,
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


def row_header(fig, aa, names, top=0.972, y=0.923):
    for p, name in enumerate(names):
        a = aa[p * 2].get_position().x0
        b = aa[2 * p + 1].get_position().x1
        fig.text((a + b) * 0.5, top, name, ha="center", va="center", fontsize=14.2, color=ink)
        fig.add_artist(Line2D([a, b], [y, y], c="#98a0a9", lw=0.62, transform=fig.transFigure))


def sweep(pdf, first=101):
    fig, ax = plt.subplots(
        1,
        4,
        figsize=(11.7, 3.55),
        gridspec_kw=dict(left=0.047, right=0.986, bottom=0.268, top=0.776, wspace=0.270),
    )
    row_header(fig, ax, ["Prompt updated after each rating", "Prompt updated every 10 ratings"])
    colors = ["#34336f", "#364fa5", "#277fb4", "#00887d", "#54a644"]
    cm = LinearSegmentedColormap.from_list("steps", colors)
    for i, a in enumerate(ax):
        h = (1, 10)[i // 2]
        j = i % 2
        a.set_title("(" + chr(97 + i) + ") " + ["Coverage change (pp)", "Set size change"][j], pad=6)
        a.set_yscale("log")
        a.set_ylim([0.225, 25.5] if j == 0 else [0.024, 3.5])
        a.set_yticks(([0.3, 0.5, 1, 2, 5, 10, 20] if j == 0 else [0.03, 0.05, 0.1, 0.2, 0.5, 1, 2]))
        a.yaxis.set_major_formatter(FuncFormatter(lambda val, pos: f"{val:g}"))
        a.yaxis.set_minor_locator(NullLocator())
        a.set_xlim(-0.014, 1.014)
        a.set_xticks(np.arange(6) / 5, ["0", "0.2", "0.4", "0.6", "0.8", "1"])
        a.tick_params(pad=2.3, length=2.6, labelsize=11.55)
        a.grid(axis="y", lw=0.44, color=gridcol)
        data = np.array([[grid[h, first, e, b][j + 2] for e in eta] for b in rho])
        bas = baseRC[h, first][j + 2]
        zer = grid[h, first, 0.0, 0.0][j + 2]
        assert a.get_ylim()[0] < min(bas, zer, data.min()) and a.get_ylim()[1] > max(
            bas, zer, data.max()
        )
        a.axhline(bas, color=rc, lw=1.67, zorder=5)
        x0 = np.r_[0.0, eta]
        data = np.column_stack((np.full(len(rho), zer), data))
        assert np.all(data[:, 0] == zer)
        for k, b in enumerate(rho):
            if k % 10:
                a.plot(x0, data[k], lw=0.55, c=cm(b), alpha=0.43, zorder=2)
        for k in [0, 10, 20, 30, 40]:
            a.plot(x0, data[k], lw=1.29, c=colors[k // 10], zorder=4, ls="solid")
    fig.text(0.518, 0.14, r"Initial step size $\eta_0$", ha="center", va="center", fontsize=13.8)
    handles = [
        Line2D(
            [],
            [],
            c=colors[i],
            lw=1.76,
            label=r"$\rho=" + v + "$" + (" (constant step)" if i == 0 else ""),
        )
        for i, v in enumerate(["0", "0.25", "0.5", "0.75", "1"])
    ]
    handles += [
        Line2D([], [], color="#829db7", lw=0.89, label="Other exponents"),
        Line2D([], [], c=rc, lw=1.9, label="Full rolling calibration"),
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.511, 0.029),
        ncol=7,
        frameon=False,
        handlelength=1.36,
        handletextpad=0.4,
        columnspacing=0.89,
        fontsize=12.6,
    )
    export(fig, "ml-aci", pdf)


with PdfPages("step-detail.pdf") as pdf:
    sweep(pdf)
