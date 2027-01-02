"""MovieLens prompt schematic for Section 2.2, using the selected Iron Man trajectory.
Figure 2.3 artwork was reused for the three movies and the agent.
The displayed ratings are from rounds 45, 62 and 101. Instructions are abbreviated.
Run with Python, Matplotlib and NumPy. All drawings are vector shapes.
"""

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

W, H = 2010, 453
unit = 72 * 6.5 / W
sf = "Segoe UI" if File("C:/Windows/Fonts/segoeui.ttf").is_file() else "DejaVu Sans"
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
fig = plt.figure(figsize=(6.5, H * 6.5 / W), dpi=W / 6.5, facecolor="white")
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
        fontsize=sz * unit,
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
            lw=lw * unit,
            zorder=z,
        )
        if r
        else Rectangle((x, y), w, h, fc=c, ec=ec, lw=lw * unit, zorder=z)
    )
    ax.add_patch(p)
    return p


def dot(x, y, r, c, ec="none", lw=1.5, z=4):
    p = Circle((x, y), r, fc=c, ec=ec, lw=lw * unit, zorder=z)
    ax.add_patch(p)
    return p


def seg(x1, y1, x2, y2, c, w=2, z=4, ls="-"):
    ax.plot([x1, x2], [y1, y2], lw=w * unit, ls=ls, c=c, zorder=z)


def poly(points, c, z=4, ec="none", lw=1.5):
    p = Polygon(points, closed=True, fc=c, zorder=z, ec=ec, lw=lw * unit, joinstyle="round")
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
    elif j == 3:  # Accretion disk
        for xx, yy in [
            (10, 8),
            (26, 11),
            (70, 9),
            (18, 41),
            (72, 39),
            (65, 49),
            (34, 49),
            (11, 23),
            (58, 3),
        ]:
            dot(x + xx, y + yy, 1, "#AEDAF0")
        disk(x + 40, y + 29, 19, "#5478B7", tile)
        dot(x + 40, y + 29, 15, "#F2A98D", z=5)
        dot(x + 40, y + 29, 12, "#0D1F39", z=6)
        poly([(x + 3, y + 46), (x + 40, y + 25), (x + 77, y + 12), (x + 40, y + 33)], "#FFCD99", 7)
        seg(x + 7, y + 44, x + 73, y + 14, "#FFF2DA", 1.8, 8)
        spark(x + 62, y + 8, 4, "#EAF5FF")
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
    r = 1.02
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
                    lw=2.4 * unit,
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
                lw=1.7 * unit,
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


# Same viewer and order as the Iron Man example in the main text.
blue = "#376BA7"
teal = "#086F69"
muted = "#506679"
goldInk = "#804315"
border = "#9FB9C4"
lightedge = "#C8D8E0"
paleblue = "#EFF5FC"
goldTint = "#FFF5D9"


def title(x, y, t, c=ink, size=38):
    return txt(x, y, t, size, c, True)


def label(x, y, t, c=ink):
    return txt(x, y, t, 33, c, True)


def ell(x, y, c="#79929F", r=3):
    for dx in [-14, 0, 14]:
        dot(x + dx, y, r, c)


def ending(t):
    return t.get_window_extent(fig.canvas.get_renderer()).x1


def tag(x, y, film, j, scale=1):
    stamp(x + 40 * scale, y, j, scale)
    return txt(x + 80 * scale + 23, y, film, 35, ink, True, "left", style="italic")


def forecast(x, y, w):
    seg(x - w, y, x + w, y, blue, 10)
    for q in (x - w, x + w):
        seg(q, y - 16, q, y + 16, blue, 5)
    dot(x, y, 15, "white", blue, 6, z=6)
    for j, (v, k) in enumerate([("3.5", "Lower"), ("4.0", "Best"), ("4.5", "Upper")]):
        xx = x + (j - 1) * w
        txt(xx, y - 47, v, 48 if j == 1 else 42, blue, True, "center")
        txt(xx, y + 46, k, 32, ink, False, "center")


# The left panel abbreviates the text sent to the agent. The movie icons are visual aids.
rect(8, 27, 1370, 418, white, 24, border, 3)
t = title(56, 27, "Prompt at round 101", navy, 41)
rect(34, 0, ending(t) - 12, 53, white, z=4)
label(53, 94, "Instructions", ink2)
txt(308, 73, "Give your best estimate of this viewer’s rating and the", 34, rust, True)
txt(308, 115, "narrowest range you believe has an 80% chance of containing it.", 34, rust, True)
seg(49, 145, 1335, 145, lightedge, 2)
label(53, 217, "Viewer’s", teal)
label(53, 256, "past ratings", teal)
for j, (cy, film, genre, rating) in enumerate(
    [(197, "Contact (1997)", "Drama, Sci-Fi", "5.0"), (277, "Easy A (2010)", "Comedy, Romance", "4.5")]
):
    tag(308, cy, film, [5, 2][j], 1)
    txt(809, cy, genre, 32, grey)
    sparkstar(1238, cy, 19)
    txt(1274, cy, rating, 37, ink, True)
for cy in (158, 237, 316):
    ell(348, cy)
rect(24, 330, 1337, 100, "#FFF6DF", 12)
label(53, 380, "Movie to rate", goldInk)
tag(308, 380, "Iron Man (2008)", 1, 1)
txt(809, 380, "Action, Adventure, Sci-Fi", 28, grey)
txt(1280, 380, "?", 45, goldInk, True, "center")
# The range is elicited from the uncalibrated agent.
seg(1403, 145, 1475, 145, ink2, 4.8)
poly([(1464, 133), (1487, 145), (1464, 157)], ink2)
rect(1510, 27, 492, 237, paleblue, 23, "#C6D9EE", 2.5)
robot_at(1590, 69, 101, True)
title(1666, 68, "Agent’s reply", blue, 42)
forecast(1756, 182, 159)


# Feedback from the viewer affects the following prompt only.
seg(1518, 284, 1996, 284, "#9BAEB9", 2.5, ls=(0, (4, 4)))
txt(1756, 318, "Viewer’s actual rating", 36, teal, True, "center")
stamp(1577, 373, 1, 0.91)
txt(1640, 373, "Iron Man", 34, ink, True, style="italic")
sparkstar(1857, 373, 21)
txt(1896, 373, "3.0", 39, ink, True)
txt(1756, 430, "Added to the next prompt", 32, muted, False, "center")


# Check bounds at the intended print size.
fig.canvas.draw()
for t in ax.texts:
    b = t.get_window_extent(fig.canvas.get_renderer())
    if b.x0 < 0 or b.x1 > W or b.y0 < 0 or b.y1 > H:
        print("Check bounds", t.get_text())
for fmt in ("pdf", "png", "svg"):
    fig.savefig(File.cwd() / ("MovieLens-prompt-compact." + fmt), facecolor="white", dpi=W / 6.5)
plt.close(fig)
