"""Figure 5.4. Illustration using the earlier full-manuscript percentage pilot.
Replay recorded hold-out query as the next submission with that round's tie variable.
The prompt update is schematic. Held-out rows do not enter the experimental history.
The submission title and memo are fictional. Human comments are paraphrases.
"""

import matplotlib as mpl

mpl.use("Agg")
from pathlib import Path as File

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import (
    Circle,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

W, H = 2010, 715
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
        "mathtext.fontset": "cm",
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
# Schematic, as in Figure 5.4. The displayed probabilities illustrate the
# procedure and are separate from the direct-logit evaluation data.
labels = np.arange(0, 12, 2)
pred = np.array([0, 0, 60, 20, 15, 5])
modelset, rcset = {4, 6}, {4, 6, 8}
p = pred / 100.0
case = {"ratings": labels}
blue = "#3268a6"
teal = "#07736b"
muted = "#506679"
goldInk = "#804315"
border = "#9FB9C4"
lightedge = "#C8D8E0"
paleblue = "#EFF5FC"
goldTint = "#FFF5D9"
inkblue = "#224D75"


def end(t):
    return t.get_window_extent(fig.canvas.get_renderer()).x1


def text_fit(x, y, t, w, s=32, c=ink, b=False, a="left", **kw):
    tt = txt(x, y, t, s, c, b, a, **kw)
    wid = tt.get_window_extent(fig.canvas.get_renderer()).width
    if wid > w:
        tt.set_fontsize(unit * s * w / wid)
        if w / wid < 0.9:
            print(f"Shrank {t} to {s * w / wid:.1f} px.")
    return tt


def arrow(x, y, x1, y1, c=ink2, a=18):
    v = np.array([x1 - x, y1 - y])
    v = v / np.linalg.norm(v)
    q = np.array([-v[1], v[0]])
    pt = np.array([x1, y1])
    seg(x, y, *(pt - v * (a - 2)), c, 4.5, 11)
    poly([pt, pt - v * a + q * a * 0.53, pt - v * a - q * a * 0.53], c, 12)


def bot(x, y, k=1):
    r = k
    rect(x - 45 * r, y - 9 * r, 90 * r, 22 * r, blue, 6, z=6)
    rect(x - 37 * r, y - 24 * r, 74 * r, 54 * r, "#F1FAFF", 15, blue, 3.3, z=7)
    rect(x - 24 * r, y - 14 * r, 54 * r, 32 * r, "#22445F", 12, z=8)
    for dx in (-11, 11):
        dot(x + (5 + dx) * r, y - 2 * r, 4 * r, "#99F4EA", z=9)
    seg(x, y - 25 * r, x, y - 36 * r, blue, 3.5, 8)
    dot(x, y - 38 * r, 5 * r, blue, z=9)


def reviewer(x, y):
    dot(x, y, 40, "#FCE4D0")
    rect(x - 16, y - 19, 32, 37, "#8E442B", 14, z=6)
    dot(x, y - 7, 14.5, "#F6B581", z=7)
    rect(x - 5, y + 3, 10, 14, "#F6B581", z=7)
    poly(
        [
            (x - 15, y - 5),
            (x - 10, y - 18),
            (x + 10, y - 20),
            (x + 16, y - 6),
            (x + 6, y - 13),
            (x - 7, y - 8),
        ],
        "#8E442B",
        8,
    )
    poly(
        [
            (x - 23, y + 25),
            (x - 17, y + 15),
            (x - 6, y + 10),
            (x, y + 17),
            (x + 6, y + 10),
            (x + 17, y + 15),
            (x + 23, y + 25),
            (x + 12, y + 31),
            (x, y + 33),
            (x - 12, y + 31),
        ],
        "#B55129",
        7,
    )
    for d in [-1, 1]:
        dot(x + 5 * d, y - 5, 1.55, navy, z=11)


def page(x, y):
    rect(x - 9, y + 9, 108, 130, "#DCEBF2", 5, "#AEC6D1", 2, 3)
    poly(
        [(x, y), (x + 82, y), (x + 108, y + 26), (x + 108, y + 130), (x, y + 130)], white, 4, navyl, 2.8
    )
    poly([(x + 82, y), (x + 108, y + 26), (x + 82, y + 26)], "#C2DEEA", 5, navyl, 2)
    for yy, w in [(16, 52), (26, 38), (42, 78), (117, 77)]:
        seg(
            x + 14,
            y + yy,
            x + 14 + w,
            y + yy,
            navyl if yy < 30 else "#A4BDCB",
            5 if yy < 30 else 3.1,
            6,
        )
    txt(x + 54, y + 80, r"$\sum_{i=1}^{n} i$", 24, inkblue, False, "center")


def head(x, y, t, c=ink, size=36):
    tt = txt(x, y, t, size, c, True)
    rect(x - 14, y - 13, end(tt) - x + 28, 26, white, 0, z=13)
    return tt


def memo_stack(x, y):
    for i in range(2, -1, -1):
        rect(
            x + 10 * i,
            y - 9 * i,
            121,
            119,
            "#E5F2F1" if i else white,
            9,
            "#7BB6AE" if i else teal,
            2.5,
            6 + 2 - i,
        )
    for pos, l in [(22, 44), (38, 84), (52, 68)]:
        seg(
            x + 16,
            y + pos,
            x + 16 + l,
            y + pos,
            teal if pos == 22 else border,
            5 if pos == 22 else 3.5,
            11,
        )
    rect(x + 14, y + 69, 92, 34, "#FBE9D9", 7, z=9)
    poly([(x + 26, y + 101), (x + 26, y + 111), (x + 41, y + 101)], "#FBE9D9", 10)
    for h in [-16, 0, 16]:
        dot(x + 60 + h, y + 86, 3.6, rust, z=12)


# Current paper and Qwen3's own memo
rect(6, 30, 672, 370, white, 23, border, 3)
shead = head(33, 29, "Current submission")
xx = end(shead) + 19
rect(xx - 10, 14, 81, 32, white, z=12)
txt(xx, 29, r"$X_i$", 43, ink)
page(41, 59)
text_fit(177, 92, "AI and the future of", 482, 36, ink, True, style="italic")
text_fit(177, 138, "mathematicians:", 482, 36, ink, True, style="italic")
text_fit(177, 180, "Slop producers or readers?", 478, 36, ink, True, style="italic")
seg(31, 245, 654, 245, lightedge, 2.5)
rect(25, 220, 375, 43, white, 2, z=5)
bot(73, 246, 0.85)
txt(132, 244, "Reader’s memo", 34, blue, True)
txt(37, 307, "AI may shift mathematicians’ time from", 32, ink)
text_fit(37, 353, "writing proofs to checking them.", 610, 32, ink)
# Prompt
rect(777, 30, 415, 370, paleblue, 23, "#B4CDE9", 3)
bot(855, 96, 1.12)
txt(929, 94, "Predictor", 38, blue, True)
txt(984, 158, "Qwen3-8B", 32, inkblue, False, "center")
seg(808, 197, 1161, 197, "#BFD2E6", 2.5)
for j, t in enumerate(["Predict how one", "assigned reviewer", "will rate this paper."]):
    txt(984, 246 + j * 49, t, 35, inkblue, True, "center")
arrow(692, 314, 764, 314, ink2)
arrow(1206, 201, 1277, 201, ink2)
# Latest ten prompt records
rect(6, 494, 1086, 210, white, 23, "#8EB9B5", 3)
head(33, 494, "Ten most recent reviews", teal, 36)
memo_stack(29, 548)
txt(199, 551, "Previous memo", 31, teal, True)
txt(480, 552, "Evaluating audio source separation", 32, ink)
txt(199, 605, "Recommendation", 30, teal, True)
yr = txt(480, 606, r"$Y_{i-1}=2$", 39, ink)
txt(end(yr) + 16, 606, "(reject)", 32, ink)
wc = txt(199, 659, "Comments", 31, rust, True)
txt(end(wc) + 17, 659, r"$W_i$", 39, rust)
text_fit(480, 659, "Useful metric, but unclear exposition.", 590, 32, rust)
arrow(984, 481, 984, 412, teal)
# Probabilities and two sets. All output cells share the same six possible ratings.
rect(1290, 30, 713, 370, white, 23, border, 3)
head(1317, 29, "Round 137", ink, 35)
xc = 1610 + np.arange(6) * 66
txt(1315, 125, "Probability", 31, ink2, True)
txt(1315, 208, "Rating", 31, ink2, True)
for i, x in enumerate(xc):
    h = 154 * p[i]
    rect(x - 21, 180 - h, 42, h, blue, 0)
    txt(x, 160 - h, "$" + str(pred[i]) + r"\%$", 28, blue, False, "center")
    txt(x, 208, "$" + str(case["ratings"][i]) + "$", 36, ink, False, "center")
seg(xc[0] - 34, 180, xc[-1] + 34, 180, steel, 2.3, 6)
seg(1313, 240, 1980, 240, lightedge, 2)
for y, name, s, c in [
    (286, "Model’s 80% set", modelset, blue),
    (353, "Rolling calibration", rcset, teal),
]:
    text_fit(1315, y, name, 260, 30, c, True)
    for x, label in zip(xc, case["ratings"]):
        if label in s:
            dot(x, y, 24, c)
            txt(x, y - 1, "$" + str(label) + "$", 34, white, False, "center")
        else:
            seg(x - 8, y, x + 8, y, "#9BB1BF", 3)
# Revealed feedback and return
rect(1290, 494, 713, 210, white, 23, "#DAA180", 3)
head(1319, 494, "Human review", rust, 36)
reviewer(1356, 563)
yj = txt(1425, 560, r"$Y_i=8$", 43, ink)
txt(end(yj) + 16, 560, "(accept)", 34, ink, True)
txt(1320, 629, r"$W_{i+1}$", 41, rust)
text_fit(1442, 613, "Thorough experiments, but the link", 536, 32, rust)
txt(1442, 660, "to prior work needs clarification.", 32, rust)
arrow(1647, 412, 1647, 481, rust)
txt(1671, 445, "Reveal", 30, rust, True)
arrow(1274, 610, 1108, 610, rust)
txt(1191, 575, "Next round", 29, rust, True, "center")
fig.canvas.draw()
for tt in ax.texts:
    b = tt.get_window_extent(fig.canvas.get_renderer())
    if b.x0 < 0 or b.x1 > W or b.y1 > H or b.y0 < 0:
        print("edge", tt.get_text())
for ext in ("pdf", "png"):
    fig.savefig("reviewer-pipeline." + ext, dpi=W / 6.5, facecolor="white")
