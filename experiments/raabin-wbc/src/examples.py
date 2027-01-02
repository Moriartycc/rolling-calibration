from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "axes.formatter.use_mathtext": True,
        "text.color": "#19253B",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    }
)
import sys

from PIL import Image

# The BMPs and ground truth are supplied by the reader. Only six are needed.
root = Path(sys.argv[1])
with np.load(Path(__file__).resolve().parents[1] / "data/boundaries.npz") as z:
    d = dict(z)
rgb, gray, gt = [], [], []
for key in d["keys"]:
    path = next(
        root / (fold + "_bmp") / (key + ".bmp")
        for fold in ["Train", "Test"]
        if (root / (fold + "_bmp") / (key + ".bmp")).exists()
    )
    with Image.open(path) as im:
        rgb.append(np.array(im.convert("RGB")))
        a = np.array(im.convert("L").resize((128, 128), Image.Resampling.BILINEAR), float)
        gray.append((a - a.min()) / (a.max() - a.min()))
    with Image.open(root / path.parent.name.replace("_bmp", "_GT_bmp") / path.name) as im:
        gt.append(np.array(im.convert("L").resize((128, 128), Image.Resampling.NEAREST)) == 100)
d.update(rgb=np.array(rgb), gray=np.array(gray), gt=np.array(gt))
col = ["#17243B", "#245FA1", "#B74211"]
tints = ["", "#258BF6", "#FF6926"]
grey = LinearSegmentedColormap.from_list(
    "micro", ["#151820", "#515460", "#878C93", "#BDC1C6", "#E4E5E7"]
)


def icon(ax, x, y, yes, sz, trans):
    color = "#087252" if yes else "#B82739"
    ax.add_patch(
        Circle((x, y), sz, fc=color, ec="white", lw=1.0, transform=trans, zorder=9, clip_on=False)
    )

    def ln(xs, ys):
        ax.add_line(
            Line2D(
                x + sz * np.array(xs),
                y + sz * np.array(ys),
                c="white",
                lw=1.74,
                solid_capstyle="round",
                solid_joinstyle="round",
                transform=trans,
                zorder=10,
                clip_on=False,
            )
        )

    if yes:
        ln([-0.5, -0.13, 0.54], [0.015, -0.35, 0.39])
    else:
        ln([-0.4, 0.4], [-0.4, 0.4])
        ln([-0.4, 0.4], [0.4, -0.4])


def draw(selected, save, mag=0):
    n = len(selected)
    w = 11.60
    left = 1.37
    dx = 0.055
    dy = 0.055
    top = 0.325
    bot = 0.475
    a = (w - left - dx * (n - 1)) / n
    h = a * 3 + 2 * dy + top + bot
    fig = plt.figure(figsize=(w, h))

    def axis(x, y, width, height):
        return fig.add_axes([x / w, y / h, width / w, height / h])

    titles = ["Microscopy\nimage", "Model\npredictions", "Rolling\ncalibration"]
    fig.text(
        (left - 0.14) / w,
        1 - 0.142 / h,
        "Image ID",
        ha="right",
        va="center",
        fontsize=16.2,
        color=col[0],
    )
    for row, name in enumerate(titles):
        y = h - top - (row + 0.5) * a - row * dy
        fig.text(
            (left - 0.14) / w,
            y / h,
            name,
            ha="right",
            va="center",
            fontsize=16.2,
            color=col[row],
            linespacing=1.11,
        )
    for i, num in enumerate(selected):
        k = list(d["ids"]).index(num)
        x = left + i * (a + dx)
        fig.text(
            (x + 0.5 * a) / w,
            1 - 0.124 / h,
            str(d["keys"][k]),
            ha="center",
            va="center",
            fontsize=12.5,
            fontfamily="STIXGeneral",
            color=col[0],
        )
        assert not mag or all(
            (
                np.where((d["maps"][k, :2] > 0).any(0) | d["gt"][k])[axisidx].min() >= mag
                and np.where((d["maps"][k, :2] > 0).any(0) | d["gt"][k])[axisidx].max() < 128 - mag
            )
            for axisidx in (0, 1)
        )
        for j, m in enumerate([-1, 0, 1]):
            ax = axis(x, h - top - (j + 1) * a - j * dy, a, a)
            im = d["rgb"][k] if j == 0 else d["gray"][k]
            ax.imshow(
                im,
                extent=(0, 128, 128, 0),
                zorder=1,
                interpolation="bilinear",
                **({} if not j else dict(cmap=grey, vmin=0, vmax=1)),
            )
            if j:
                p = d["maps"][k, m]
                q = np.zeros((128, 128, 4))
                q[:, :, :3] = to_rgb(tints[j])
                q[:, :, 3] = np.where(p > 0, 0.32 + 0.68 * p**0.42, 0)
                ax.imshow(q, extent=(0, 128, 128, 0), interpolation="bilinear", zorder=2)
                coords = np.arange(128) + 0.5
                outline = ax.contour(
                    coords, coords, d["gt"][k], levels=[0.5], colors="white", linewidths=0.84, zorder=3
                )
                outline.set_path_effects(
                    [pe.withStroke(linewidth=1.47, foreground=(0.065, 0.09, 0.145, 0.82))]
                )
                corner = 0.166 / a
                assert not ((d["maps"][k, m] > 0) | d["gt"][k])[
                    mag : mag + int((0.166 + 0.115) / a * (128 - 2 * mag)),
                    128 - mag - int((0.166 + 0.115) / a * (128 - 2 * mag)) :,
                ].any()
                icon(ax, 1 - corner, 1 - corner, bool(d["hit"][k, m]), 0.114 / a, ax.transAxes)
            ax.set_xlim(mag, 128 - mag)
            ax.set_ylim(128 - mag, mag)
            ax.set_axis_off()
    leg = axis(0, 0, w, bot)
    leg.set_xlim(-0.82, w - 0.82)
    leg.set_ylim(0, bot)
    leg.axis("off")
    cy = 0.202
    leg.plot([1.015, 1.38], [cy, cy], solid_capstyle="round", lw=4, c="#24384D")
    leg.plot([1.015, 1.38], [cy, cy], solid_capstyle="round", lw=1.65, c="white")
    leg.text(1.49, cy, "Expert mask", va="center", fontsize=15.1)
    for v, x0 in enumerate([3.12, 3.313]):
        leg.add_patch(Rectangle((x0, cy - 0.073), 0.174, 0.146, ec="none", fc=tints[v + 1], alpha=0.92))
    leg.text(3.60, cy, "Accepted mask boundaries", va="center", fontsize=15.1)
    for x0, b, label in [(6.70, True, "Covered"), (8.14, False, "Missed")]:
        icon(leg, x0, cy, b, 0.128, leg.transData)
        leg.text(x0 + 0.196, cy, label, va="center", fontsize=15.1)
    fig.savefig(save + ".png", dpi=141, bbox_inches="tight", pad_inches=0.055)
    fig.savefig(save + "-check.png", dpi=80, bbox_inches="tight", pad_inches=0.055)
    fig.savefig(save + ".pdf", dpi=248, bbox_inches="tight", pad_inches=0.055)
    plt.close(fig)
    print(save, selected, "size", w, round(h, 2), "relative height", round(h / w, 3))


draw(d["ids"], "tyche-nucleus", 0)
