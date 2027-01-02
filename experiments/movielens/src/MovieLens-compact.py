"""MovieLens, round 101. A real, deliberately selected example for Figure 2.3."""

import matplotlib as mpl

mpl.use("Agg")
from pathlib import Path as File

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import (
    Arc,
    Circle,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)
from matplotlib.transforms import Affine2D

W, H = 2010, 830
sf = "Segoe UI" if File("C:/Windows/Fonts/segoeui.ttf").is_file() else "DejaVu Sans"
font = "Georgia" if File("C:/Windows/Fonts/georgia.ttf").is_file() else "DejaVu Serif"
mpl.rcParams.update(
    {
        "font.family": sf,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "mathtext.fontset": "dejavusans",
    }
)
ink = "#132F42"
ink2 = "#25465D"
grey = "#4B6171"
steel = "#889EAA"
line = "#D7E1E5"
blue = "#3F65A2"
bluebg = "#EAF1FB"
orange = "#B54722"
orangebg = "#FDEEE7"
gold = "#F6AD31"
teal = "#086F69"
light = "#E8F6F3"
fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="white")
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
ax.set_aspect("equal")
ax.axis("off")


def txt(x, y, t, sz=26, c=ink, b=False, a="left", family=sf, **opts):
    return ax.text(
        x,
        y,
        t,
        ha=a,
        va="center",
        fontsize=sz * 0.72,
        color=c,
        weight="bold" if b else "normal",
        family=family,
        zorder=16,
        **opts,
    )


def rect(x, y, w, h, c, r=0, ec="none", lw=1.5, z=1):
    p = (
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=c,
            edgecolor=ec,
            lw=lw * 0.72,
            zorder=z,
        )
        if r
        else Rectangle((x, y), w, h, fc=c, ec=ec, lw=lw * 0.72, zorder=z)
    )
    ax.add_patch(p)
    return p


def dot(x, y, r, c, ec="none", lw=1.5, z=4):
    p = Circle((x, y), r, fc=c, ec=ec, lw=lw * 0.72, zorder=z)
    ax.add_patch(p)
    return p


def seg(x1, y1, x2, y2, c, w=2, z=4, ls="-"):
    ax.plot([x1, x2], [y1, y2], lw=w * 0.72, ls=ls, c=c, zorder=z)


def poly(points, c, z=4, ec="none", lw=1.5):
    p = Polygon(points, closed=True, fc=c, zorder=z, ec=ec, lw=lw * 0.72, joinstyle="round")
    ax.add_patch(p)
    return p


def disk(x, y, r, c, clip):
    d = dot(x, y, r, c, z=3)
    d.set_clip_path(clip)


def spark(x, y, r, c):
    poly(
        [
            (x, y - r),
            (x + r * 0.19, y - r * 0.2),
            (x + r, y),
            (x + r * 0.19, y + r * 0.2),
            (x, y + r),
            (x - r * 0.19, y + r * 0.2),
            (x - r, y),
            (x - r * 0.19, y - r * 0.2),
        ],
        c,
    )


def linearrow(x0, y, x1, c=ink2):
    seg(x0, y, x1 - 6, y, c, 3)
    poly([(x1 - 13, y - 7), (x1, y), (x1 - 13, y + 7)], c)


def banner(x, y, title, sub, c):
    p = txt(x, y, title, 34, c, True)
    x2 = x + p.get_window_extent(fig.canvas.get_renderer()).width + 31
    seg(x2, y - 15, x2, y + 15, line, 2)
    txt(x2 + 30, y, sub, 28, grey)


def smallset(x, y, vals, c):
    for j, v in enumerate(vals):
        q = x + (j - (len(vals) - 1) * 0.5) * 77
        rect(q - 34, y - 26, 68, 52, c, 8)
        txt(q, y, str(v), 29, white, True, "center")


white = "#FFFFFF"
rust = "#AF431C"
warm = "#FFF2E9"
clay = "#D27547"
brown = "#8D3A1B"
sky = "#ECF3FA"
navy = "#163549"
navyl = "#2E536A"


# Original simple movie motifs. All artwork is vector.
def art(x, y, j):
    tile = rect(x, y, 80, 58, ["#F1A469", "#2B2634", "#ECBB60", "#18284A", "#972F3E", "#0E3650"][j], 6)
    if j == 0:  # Sunset over Los Angeles
        disk(x + 23, y + 19, 12, "#FFE7AA", tile)
        poly(
            [
                (x, y + 32),
                (x + 16, y + 26),
                (x + 34, y + 36),
                (x + 52, y + 28),
                (x + 80, y + 35),
                (x + 80, y + 56),
                (x, y + 56),
            ],
            "#B55F5D",
            4,
        )
        rect(x, y + 44, 80, 14, "#453E55", z=5)
        for u, v, w in [(6, 38, 10), (17, 42, 13), (31, 36, 13), (46, 28, 12), (65, 32, 10)]:
            rect(x + u, y + v, w, 51 - v, "#453E55", z=5)
        for dx, dy in ((61, 12), (70, 20)):
            seg(x + dx - 2, y + 37, x + dx, y + dy, "#453E55", 2.7, 6)
            for w, h in [(-11, 2), (10, 1), (5, 6), (-6, 7), (-6, -4), (5, -3)]:
                poly(
                    [
                        (x + dx - 2, y + dy),
                        (x + dx + w * 0.57, y + dy + h * 0.4 - 2),
                        (x + dx + w, y + dy + h),
                        (x + dx + 1, y + dy + 2),
                    ],
                    "#453E55",
                    7,
                )
        seg(x + 18, y + 52, x + 41, y + 52, "#EBC290", 2.1, 7)
        seg(x + 53, y + 52, x + 60, y + 52, "#EBC290", 2.1, 7)
    elif j == 1:
        poly([(x + 3, y + 3), (x + 77, y + 3), (x + 77, y + 56), (x + 3, y + 56)], "#9C2C27", 4)
        for r, c, z in [
            (26, "#E68C32", 5),
            (21, "#502C3C", 6),
            (16, "#F3CD7C", 7),
            (12, "#284558", 8),
            (8, "#DEF7FF", 9),
        ]:
            poly(
                [
                    (x + 40 + r * np.cos(j * np.pi / 4), y + 30 + r * np.sin(j * np.pi / 4))
                    for j in range(8)
                ],
                c,
                z,
            )
    elif j == 2:  # Railway through the forest
        disk(x + 41, y + 17, 10, "#FFE7A1", tile)
        poly(
            [
                (x, y + 34),
                (x + 22, y + 17),
                (x + 41, y + 32),
                (x + 64, y + 15),
                (x + 80, y + 33),
                (x + 80, y + 57),
                (x, y + 57),
            ],
            "#518875",
        )
        rect(x, y + 34, 80, 24, "#1E5145", z=5)
        for xx, yy in [(9, 8), (19, 16), (63, 13), (72, 4)]:
            poly([(x + xx - 8, y + yy + 28), (x + xx, y + yy), (x + xx + 8, y + yy + 28)], "#163F37", 6)
            seg(x + xx, y + yy + 9, x + xx, y + 43, "#163F37", 2.4, 6)
        for n in [0, 1, 2, 3, 4]:
            a = 3 + 1.4 * n * n
            seg(
                x + 40 - a,
                y + 32 + n * n * 1.4,
                x + 40 + a,
                y + 32 + n * n * 1.4,
                "#CB9A61",
                2 + n * 0.35,
                7,
            )
        for d in (-1, 1):
            seg(x + 40 + d * 2, y + 31, x + 40 + d * 19, y + 57, "#F9D79A", 2.2, 8)
    elif j == 3:
        for col in range(10):
            for i in range(1 + (col * 7 + 3) % 5 + 2):
                px = x + 6 + 7.5 * col
                py = y + 5 + i * 7
                cc = ["#37836C", "#47A38C", "#67D6A0", "#A3E9B7", "#CAFFE7"][(col + i * 2) % 5]
                seg(px, py, px, py + 3.8, cc, 1.8, 5)
                if (col + 2 * i) % 3:
                    seg(px - 2, py + 1.9, px + 2, py + 1.9, cc, 1.4, 6)
    elif j == 4:  # Classic film projector
        poly([(x + 50, y + 28), (x + 79, y + 15), (x + 79, y + 54), (x + 50, y + 39)], "#F3AA60", 3)
        for xx in [19, 41]:
            dot(x + xx, y + 16, 11, "#FFDB90", z=5)
            for a in np.arange(4) * np.pi / 2:
                dot(x + xx + 5.5 * np.cos(a), y + 16 + 5.5 * np.sin(a), 2.3, "#923747", z=6)
        rect(x + 11, y + 27, 37, 17, "#FFD182", 3, z=5)
        rect(x + 17, y + 32, 14, 4, "#90323C", 2, z=6)
        poly([(x + 47, y + 32), (x + 56, y + 27), (x + 56, y + 43), (x + 47, y + 38)], "#FFF4BF", 7)
        for d in (-1, 1):
            seg(x + 29, y + 43, x + 29 + d * 10, y + 53, "#FFD182", 3, 7)
    else:  # Radio telescope
        for xx, yy in [
            (6, 8),
            (24, 13),
            (46, 4),
            (22, 28),
            (59, 17),
            (54, 29),
            (73, 33),
            (6, 30),
            (47, 23),
            (75, 8),
        ]:
            dot(x + xx, y + yy, 1.1, "#C7F5FF")
        spark(x + 64, y + 9, 6, "#FFE9AB")
        poly(
            [
                (x, y + 49),
                (x + 18, y + 42),
                (x + 37, y + 49),
                (x + 60, y + 38),
                (x + 80, y + 43),
                (x + 80, y + 58),
                (x, y + 58),
            ],
            "#36778B",
            4,
        )
        for d in (-1, 1):
            seg(x + 31, y + 32, x + 31 + d * 10, y + 52, "#FBE5A9", 3, 6)
        poly(
            [(x + 11, y + 10)]
            + [
                (x + 11 + 37 * t - 23 * t * (1 - t), y + 10 + 29 * t + 42 * t * (1 - t))
                for t in np.linspace(0, 1, 29)
            ],
            "#ABDFDD",
            7,
        )
        seg(x + 11, y + 10, x + 48, y + 39, "#F7FAE6", 2.4, 8)
        seg(x + 11, y + 10, x + 40, y + 11, "#D0EEE0", 1.6, 8)
        seg(x + 40, y + 11, x + 48, y + 39, "#D0EEE0", 1.6, 8)
        seg(x + 29, y + 25, x + 40, y + 11, "#F4FFDD", 2, 8)
        dot(x + 40, y + 11, 3, "#FFC761", z=9)


def stamp(x, y, j, scale=1):
    was = set(ax.get_children())
    art(0, 0, j)
    tr = Affine2D().scale(scale).translate(x - 40 * scale, y - 29 * scale) + ax.transData
    new = [a for a in ax.get_children() if a not in was]
    for a in new:
        a.set_transform(tr)
        a.set_zorder(a.get_zorder() + 3)
        if hasattr(a, "get_linewidth"):
            a.set_linewidth(a.get_linewidth() * scale)
    for a in new[1:]:
        if a.get_clip_path() is not None:
            a.set_clip_path(new[0])


def robot_at(x, y, n, current=False, face=1):
    # Past agents use lighter ink, with a legible yellow round tag.
    c = blue if current else "#71A8A4"
    eyec = "#22445F" if current else "#506F7D"
    r = 1.03
    rect(x - 45 * r, y - 9 * r, 90 * r, 22 * r, c, 6, z=6)
    rect(x - 37 * r, y - 24 * r, 74 * r, 54 * r, "#F1FAFF" if current else "#F6FBFA", 15, c, 3.3, z=7)
    rect(x - 27 * r + face * 3, y - 14 * r, 54 * r, 32 * r, eyec, 12, z=8)
    for dx in (-11, 11):
        if n in [31, 64]:
            ax.add_patch(
                Arc(
                    (x + face * 7 + dx * r, y + 1),
                    10 * r,
                    10 * r,
                    theta1=195,
                    theta2=345,
                    color="#C2F4E7",
                    lw=2.4,
                    zorder=9,
                )
            )
        else:
            dot(x + face * 7 + dx * r, y - 2, 4 * r, "#99F4EA" if current else "#BCF2E3", z=9)
    if not current:
        ax.add_patch(
            Arc(
                (x + face * 7, y + 4),
                13 * r,
                9 * r,
                theta1=15,
                theta2=165,
                color="#CCF6EE",
                lw=1.7,
                zorder=9,
            )
        )
    # Angled sticky note, with a folded corner.
    a = face * (0.06 if current else 0.105)

    def note(lx, ly):
        return (x + lx * np.cos(a) - ly * np.sin(a), y + ly * np.cos(a) + lx * np.sin(a))

    pts = [(-29, -61), (29, -61), (29, -32), (18, -21), (-29, -21)]
    poly([note(*p) for p in pts], "#FFE588" if current else "#FFEC9B", 10, "#D2AD4A", 1.4)
    poly([note(*p) for p in [(29, -32), (18, -32), (18, -21)]], "#DEBA57", 11)
    xx, yy = note(-1, -42)
    txt(xx, yy, str(n), 24, ink, True, "center", rotation=-np.degrees(a))


def sparkstar(x, y, r=18):
    a = np.arange(10) * np.pi / 5 - np.pi / 2
    v = np.array([x, y]) + np.c_[np.cos(a), np.sin(a)] * np.tile([r, 0.5 * r], 5)[:, None]
    poly(v, "#FFCE4B", 11, "#925A08", 1.8)


def bracket(x, y0, y1, c, w=11, cap=16):
    seg(x, y0, x, y1, c, w, 6)
    for yy in [y0, y1]:
        seg(x - cap, yy, x + cap, yy, c, 5.5, 7)


def mark(x, y, hit):
    c = teal if hit else "#B34137"
    dot(x, y, 18, white, c, 2, z=11)
    if hit:
        seg(x - 8, y, x - 2, y + 6, c, 4, 12)
        seg(x - 2, y + 6, x + 9, y - 7, c, 4, 12)
    else:
        seg(x - 6.5, y - 6.5, x + 6.5, y + 6.5, c, 4, 12)
        seg(x - 6.5, y + 6.5, x + 6.5, y - 6.5, c, 4, 12)


# Actual rounds selected for their varied ratings, from the every-reveal arm.
# Selected for near-target rolling coverage and model undercoverage.
# Refresh after each reveal, rounds start after the 20 initialization ratings.
rounds = [19, 35, 45, 62, 80, 101]
movies = ["Alien", "Crank", "Contact", "Easy A", "Jade", "Iron Man"]
artwork = [4, 0, 5, 2, 3, 1]
ratings = [5.0, 5.0, 5.0, 4.5, 4.5, 3.0]
model = [[3.5, 5.0], [3.0, 4.0], [3.5, 4.5], [3.5, 4.5], [2.0, 3.0], [3.5, 4.5]]
cal = [[3.5, 5.0], [2.5, 4.5], [3.5, 5.0], [3.0, 4.5], [2.5, 5.0], [3.0, 5.0]]
# Cumulative next-movie coverage through round 101 (all movies, one selected order).
hits = [63, 81]
blue = "#376BA7"
rust = "#B94E23"
gold = "#ECAD35"
x0 = 86
dx = 278
end = x0 + 6 * dx
xs = np.arange(6) * dx + x0 + dx / 2

# Top: single agent moving through the stream.
txt(14, 48, "Round", 25, grey, True)
seg(105, 49, xs[-1] - 104, 49, "#9FB6CE", 3)
for x, n in zip(xs[:-1], rounds[:-1]):
    dot(x, 49, 25, white, "#7F9FBE", 2.5)
    txt(x, 48, str(n), 26, blue, True, "center")
    if n != rounds[-2]:
        linearrow(x + 60, 49, x + dx / 2 + 5, "#87AACA")
x = xs[-1]
for j in [-1, 0, 1]:
    seg(x - 94 + j * 6, 54 + j * 12, x - 58, 54 + j * 12, blue, 3)
robot_at(x, 66, 101, True)
# Filmstrip
rect(x0 - 2, 104, dx * 6 + 4, 137, navy, 11)
for x in np.linspace(x0 + 13, end - 13, 71):
    for yy in (113, 232):
        rect(x - 6.6, yy - 3.7, 13.2, 7.4, "#E9F3F7", 2, z=2)
for j, x in enumerate(xs):
    rect(x - dx / 2 + 5, 122, dx - 10, 101, "#F6FAFC" if j < 5 else "#FFF3D8", 6, z=2)
    stamp(x, 155, artwork[j], 0.975)
    txt(x, 202, movies[j], 26.5, ink, True, "center", style="italic")
# Chart
left = x0
top = 266
bottom = 527


def Y(v):
    return bottom - (v - 0.5) * (bottom - top) / 4.5


rect(end - dx, 244, dx, 304, "#FFF9EB", 6)
for k in range(7):
    seg(left + dx * k, 243, left + dx * k, 546, "#DBE4E8", 1, 1)
for v in np.arange(0.5, 5.1, 0.5):
    yy = Y(v)
    txt(left - 9, yy, "%g" % v, 24, grey, False, "right")
    seg(
        left,
        yy,
        end,
        yy,
        "#CCD7DF" if v % 1 == 0 else "#E2E8EC",
        1.4 if v % 1 == 0 else 1.2,
        2,
        ls="-" if v % 1 == 0 else (0, (2, 4)),
    )
txt(17, 396, "Ratings", 25, ink, True, "center", rotation=90)
for j, x in enumerate(xs):
    yy = Y(ratings[j])
    for d, bounds, col in [(-1, model[j], blue), (1, cal[j], rust)]:
        bracket(x + d * 57, Y(bounds[0]), Y(bounds[1]), col, 11, 17)
    seg(x - 73, yy, x + 73, yy, "#AD7C1E", 2.8, 5)
    sparkstar(x, yy, 18)
    for d, bounds, col in [(-1, model[j], blue), (1, cal[j], rust)]:
        covered = bounds[0] <= ratings[j] <= bounds[1]
        if covered:
            dot(x + d * 57, yy, 7.2, "#FFCF53", col, 3.4, z=10)
        mark(x + d * 98, Y((bounds[0] + bounds[1]) / 2), covered)
# Summary and legend
panel_left, panel_right = end + 22, W - 16
sx = (panel_left + panel_right) / 2
txt(sx, 28, "80% target", 33, ink, True, "center")
txt(sx, 62, "for both methods", 23, grey, False, "center")
seg(panel_left + 2, 90, panel_right - 2, 90, line, 1.6)
txt(sx, 115, "Empirical coverage", 23.75, ink, True, "center")
for j, (method, c, tint) in enumerate([("Model", blue, sky), ("Rolling calibration", rust, warm)]):
    yy = 142 + 139 * j
    rect(panel_left, yy, panel_right - panel_left, 129, tint, 12)
    txt(sx, yy + 25, method, 22.8, c, True, "center")
    bracket(sx - 77, yy + 53, yy + 77, c, 8, 9)
    txt(sx + 17, yy + 66, f"{100 * hits[j] / 101:.1f}%", 43, c, True, "center")
    txt(sx, yy + 105, f"{hits[j]} of 101 ratings", 23.5, ink, False, "center")
sparkstar(panel_left + 17, 440, 16)
txt(panel_left + 46, 439, "Viewer’s rating", 23.5, ink, True)
for row, covered in enumerate((True, False)):
    yy = 482 + row * 42
    mark(panel_left + 17, yy, covered)
    txt(panel_left + 46, yy - 1, "Covered" if covered else "Uncovered", 23.5, ink, True)
# At each comparison the same round-101 agent consults a historical snapshot.
guide = xs[-1] + 57
seg(17, 557, guide - 39, 557, line, 2)
seg(guide + 39, 557, 1990, 557, line, 2)
banner(
    22,
    589,
    "Rolling calibration",
    "The agent at round 101 asks each past snapshot to assess its movie and Iron Man.",
    ink,
)
for j, x in enumerate(xs[:-1]):
    # The pair of movies is assessed by the historical snapshot, on the left.
    if j > 0:
        seg(x - dx / 2, 628, x - dx / 2, 809, "#D8E2E7", 1.8)
    yy = 657
    rect(x - 105, yy - 35, 210, 70, "#EDF8F5", 16, "#A6CFC7", 2)
    poly([(x - 39, yy + 32), (x - 5, yy + 32), (x - 46, yy + 51)], "#EDF8F5", 4)
    seg(x - 39, yy + 35, x - 46, yy + 51, "#A6CFC7", 2, 5)
    seg(x - 46, yy + 51, x - 5, yy + 35, "#A6CFC7", 2, 5)
    stamp(x - 58, yy, artwork[j], 0.87)
    stamp(x + 58, yy, artwork[-1], 0.87)
    seg(x - 13, yy, x + 13, yy, grey, 2.6)
    for a in [-1, 1]:
        poly([(x + a * 18, yy), (x + a * 9, yy + 6), (x + a * 9, yy - 6)], grey, 4)
    robot_at(x - 65, 776, rounds[j], False, 1)
    robot_at(x + 65, 776, 101, True, -1)
    for d in (-1, 1):
        seg(x + d * 8, 749, x + d * 17, 739, "#6C8B99", 3.5)
    seg(x, 745, x, 732, "#6C8B99", 3.5)
# The output sits below the sixth movie and the coverage summary.
out_left, out_right = x0 + 5 * dx + 34, panel_right
out_center = (out_left + out_right) / 2
linearrow(xs[-2] + 127, 719, out_left - 11, clay)
rect(out_left, 628, out_right - out_left, 177, warm, 15)
txt(out_center, 660, "Combine 100 comparisons", 30, rust, True, "center")
txt(out_center, 705, "Calibrated set for Iron Man", 27, ink, False, "center")
smallset(out_center, 765, [3, 3.5, 4, 4.5, 5], rust)
seg(guide, 626, guide, Y(3) + 22, clay, 3.2, ls=(0, (5, 4)))
poly([(guide - 7, Y(3) + 30), (guide + 7, Y(3) + 30), (guide, Y(3) + 16)], clay)
for fmt in ("pdf",):
    fig.savefig(File.cwd() / ("MovieLens-compact-art." + fmt), facecolor="white", dpi=165)
