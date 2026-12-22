#!/usr/bin/env python
"""Figure 1: invented patient scenario (a) and workflow (b). Drawn from code; no data are read.

    python make_figure_1.py [output folder]
"""
import math
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
MM = 1 / 25.4
W, H = 180, 158
INK, SOFT, LINE, PALE = "#1F2933", "#5B6773", "#C9D1D9", "#F6F8FA"
SET = "#0B4F8A"
TYPE = {"Patient and history": "#009E73", "Complaint": "#CC79A7", "Vital sign": "#E69F00",
        "ECG": "#56B4E9", "Laboratory": "#D55E00"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Inter", "Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "font.size": 7, "text.color": INK})
fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def text(x, y, s, size=7, color=INK, weight="normal", ha="center", va="center", z=10, **k):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=z, **k)


def box(x, y, w, h, fc="white", ec=LINE, lw=.8, r=2, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def dot(x, y, r, fc, ec="white", lw=.8, z=5, ls="-"):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))


def arrow(a, b, color=INK, lw=1.3, rad=0, ls="-", z=8, size=9, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=size, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z))


# ---------------------------------------------------------------- (a) scenario
NODES = {  # name: (dx, dy, label side, type)
    "Chest pain": (-16, 12, 1, "Complaint"), "ST depression": (0, 16.5, 1, "ECG"),
    "Troponin T": (16, 12, 1, "Laboratory"), "Age 74": (-20, -1, -1, "Patient and history"),
    "Coronary disease": (20, -1, -1, "Patient and history"), "Male sex": (-14.5, -14, -1, "Patient and history"),
    "Heart rate": (0, -17, -1, "Vital sign"), "Systolic pressure": (14.5, -14, -1, "Vital sign")}
STEP = [
    dict(t="$T_0$", when="ECG + 5 min", new="history, triage, first ECG", risk=14, cat="intermediate", more=10,
         inset=["ST depression", "Chest pain", "Age 74", "Coronary disease", "Male sex", "Heart rate"],
         gone=[], sub={"Heart rate": "high"}, drift=None),
    dict(t="$T_1$", when="arrival + 1 h", new="new vital signs", risk=16, cat="intermediate", more=16,
         inset=["ST depression", "Chest pain", "Age 74", "Coronary disease", "Male sex", "Systolic pressure"],
         gone=["Heart rate"], sub={"Heart rate": "now typical"}, drift="1 of 7 findings = 0.14"),
    dict(t="$T_3$", when="arrival + 3 h", new="first troponin result", risk=46, cat="high", more=22,
         inset=["ST depression", "Chest pain", "Age 74", "Coronary disease", "Troponin T"],
         gone=["Male sex", "Systolic pressure"], sub={"Troponin T": "very high", "Heart rate": "typical"},
         drift="2 of 7 findings = 0.29")]
rnd = random.Random(11)
MORE = []
NAMED = [(a, b) for a, b, _, _ in NODES.values()]
while len(MORE) < 22:                                    # further recorded findings, same place at all times
    x, y = rnd.uniform(-22, 22), rnd.uniform(-15, 14)
    d = math.hypot(x, y)
    if d < 7.2 or (x / 22.5) ** 2 + (y / 16) ** 2 > 1:
        continue
    near = min(abs(x * b - y * a) / math.hypot(a, b) if x * a + y * b > 0 else 9 for a, b in NAMED)
    label = any(abs(x - a) < 9 and -1 < (y - b) * s < (12 if a == 20 else 7.5) for a, b, s, _ in NODES.values())
    if near < 1.7 or label or any(math.hypot(x - a, y - b) < 2.7 for a, b in MORE):
        continue
    MORE.append((x, y))

text(2, 155, "a", 10, weight="bold", ha="left")
text(6.5, 155, "One patient, three decision times", 8.5, weight="bold", ha="left")
text(178, 155, "Invented example, not a real patient", 7, SOFT, ha="right", style="italic")
CW, X0, GAP, Y0, CH = 53.6, 1, 8.6, 77.5, 74
for i, s in enumerate(STEP):
    x = X0 + i * (CW + GAP); cx, cy = x + CW / 2, Y0 + 40
    box(x, Y0, CW, CH, fc=PALE)
    text(x + 3, Y0 + CH - 4.6, s["t"], 11, SET, "bold", ha="left")
    text(x + 9.5, Y0 + CH - 3.4, s["when"], 7.2, weight="bold", ha="left")
    text(x + 9.5, Y0 + CH - 6.6, "Arrives: " + s["new"], 6.6, SOFT, ha="left")
    for a, b in MORE[:s["more"]]:
        ax.plot([cx, cx + a], [cy, cy + b], color="#E3E8ED", lw=.5, zorder=2)
        dot(cx + a, cy + b, .85, "#CBD3DB", lw=.4, z=3)
    for n, (a, b, side, ty) in NODES.items():
        if n == "Troponin T" and i < 2:
            continue
        inset, c = n in s["inset"], TYPE[ty]
        ax.plot([cx, cx + a], [cy, cy + b], color=SET if inset else "#D5DCE3", lw=1.7 if inset else .6, zorder=4 if inset else 2)
        if inset:
            dot(cx + a, cy + b, 2.75, SET, SET, .5, 5); dot(cx + a, cy + b, 2.0, c, "white", .8, 6)
        else:
            dot(cx + a, cy + b, 1.75, "white", c, 1.0, 5, "--" if n in s["gone"] else "-")
        lab = n.replace(" ", "\n") if n == "Coronary disease" else n
        ly = cy + b + side * (4.5 if inset else 3.6)
        text(cx + a, ly + (1.2 if "\n" in lab else 0), lab, 6.6, INK if inset else SOFT, "bold" if inset else "normal", va="top" if "\n" in lab else "center", linespacing=1.15)
        if n in s["sub"]:
            text(cx + a, ly + side * 2.6, s["sub"][n], 6.2, SOFT)
    dot(cx, cy, 4.1, "white", SET, 1.4, 7); text(cx, cy, "Visit", 6.4, SET, "bold")
    # risk bar and set summary
    by, bx, bw = Y0 + 9.6, x + 13, CW - 17
    text(x + 3, by + 1.1, "Risk", 7, weight="bold", ha="left")
    ax.add_patch(Rectangle((bx, by), bw, 2.2, fc="#E3E8ED", ec="none", zorder=3))
    ax.add_patch(Rectangle((bx, by), bw * s["risk"] / 75, 2.2, fc="#D55E00" if s["cat"] == "high" else "#E69F00", ec="none", zorder=4))
    text(bx + bw * s["risk"] / 75 + 1.2, by + 1.1, f"{s['risk']}% {s['cat']}", 6.6, ha="left", weight="bold")
    text(x + 3, Y0 + 6.2, "Set", 7, weight="bold", ha="left")
    text(bx, Y0 + 6.2, f"{len(s['inset'])} findings, certified", 6.6, ha="left")
    text(x + 3, Y0 + 2.7, "Drift", 7, weight="bold", ha="left")
    text(bx, Y0 + 2.7, s["drift"] or "first explanation", 6.6, ha="left")
    if i:
        xa = x - GAP
        arrow((xa + .4, cy), (x - .3, cy), SET, 2.0, size=11)
        text(xa + GAP / 2, cy + 3.4, "JPS-T", 6.6, SET, "bold")

# legend
ly = 73.2; lx = 2
dot(lx + 2, ly, 2.0, SET, SET, .5); dot(lx + 2, ly, 1.45, "white", "white", .5, 6)
text(lx + 5, ly, "in the certified set", 6.6, ha="left"); lx += 29
dot(lx + 1.5, ly, 1.35, "white", SOFT, .9, ls="--"); text(lx + 4, ly, "left the set", 6.6, ha="left"); lx += 20
dot(lx + 1.4, ly, 1.35, "white", SOFT, .9); dot(lx + 4.4, ly, .85, "#CBD3DB"); text(lx + 6.3, ly, "recorded, not in the set", 6.6, ha="left"); lx += 39
for k, w in zip(TYPE, (28, 17, 16, 11, 16)):
    dot(lx + 1.3, ly, 1.3, TYPE[k]); text(lx + 3.6, ly, k, 6.6, ha="left"); lx += w

# ---------------------------------------------------------------- (b) workflow
text(2, 66.4, "b", 10, weight="bold", ha="left")
text(6.5, 66.4, "How JustiGraph works at each decision time", 8.5, weight="bold", ha="left")
WY, WH = 11, 45
XS = [1, 34, 65.5, 97, 130]; WS = [28.5, 27, 27, 28.5, 49]
HEAD = ["Evidence graph", "Risk model", "JPS search", "Audit", "Narrative"]
COL = ["#EEF3F8", "#EEF3F8", "#FFF4E3", "#FFF4E3", "#E9F6F0"]
EDGE = ["#9DB4CB", "#9DB4CB", "#E3B25C", "#E3B25C", "#7BBFA3"]
for k, (x, w) in enumerate(zip(XS, WS)):
    box(x, WY, w, WH, COL[k], EDGE[k], 1)
    dot(x + 4, WY + WH - 4, 2.1, EDGE[k], EDGE[k]); text(x + 4, WY + WH - 4.05, str(k + 1), 7, "white", "bold")
    text(x + 7.3, WY + WH - 4, HEAD[k], 7.2, weight="bold", ha="left")
    if k:
        arrow((XS[k - 1] + WS[k - 1] + .5, WY + WH / 2 + 5), (x - .5, WY + WH / 2 + 5), INK, 1.5, size=9)
NOTE = ["Each recorded finding\nis a node. Missing data\nare not imputed.", "An attention network\nestimates the risk\nbefore any explanation.",
        "Adds the most useful\nfinding, then drops all\nthat are not needed.", "The estimate must hold\nin at least 80% of 1000\nnew random contexts."]
for k in range(4):
    text(XS[k] + WS[k] / 2, WY + 6.6, NOTE[k], 6.4, SOFT, linespacing=1.3)
PT = [(-7, 5), (0, 8), (7, 5), (-9, -1), (9, -1), (-6, -7), (0, -8.5), (6, -7)]
CO = ["#CC79A7", "#56B4E9", "#D55E00", "#009E73", "#009E73", "#009E73", "#E69F00", "#E69F00"]
IN = {0, 1, 2, 3, 4}
cy = WY + 26.5
# 1 graph
cx = XS[0] + WS[0] / 2
for (a, b), c in zip(PT, CO):
    ax.plot([cx, cx + a], [cy, cy + b], color="#A9B6C3", lw=.8, zorder=3); dot(cx + a, cy + b, 1.5, c)
dot(cx, cy, 2.3, "white", SET, 1.2)
# 2 model
cx = XS[1] + WS[1] / 2 - 1.8; L = [[-6, -2, 2, 6], [-4, 0, 4], [0]]; xx = [-8.5, -1.5, 5]
for j in range(2):
    for p in L[j]:
        for q in L[j + 1]:
            ax.plot([cx + xx[j], cx + xx[j + 1]], [cy + 1.5 + p, cy + 1.5 + q], color="#A9B6C3", lw=.6, zorder=3)
for j in range(3):
    for p in L[j]:
        dot(cx + xx[j], cy + 1.5 + p, 1.35, SET if j == 2 else "#7D97B2")
text(cx + 7, cy + 1.5, "46%", 7.4, "#B34700", "bold", ha="left"); text(cx, cy - 8.4, "$f(V)$", 7.4, SOFT)
# 3 search
cx = XS[2] + WS[2] / 2
for j, ((a, b), c) in enumerate(zip(PT, CO)):
    if j in IN:
        ax.plot([cx, cx + a], [cy, cy + b], color=SET, lw=1.5, zorder=3); dot(cx + a, cy + b, 2, SET, SET, .4); dot(cx + a, cy + b, 1.4, c, "white", .6, 6)
    else:
        dot(cx + a, cy + b, 1.4, "white", "#A9B6C3", .9, ls="--")
dot(cx, cy, 2.3, "white", SET, 1.2, 7); text(cx, cy - .05, "$S$", 6.6, SET, "bold")
# 4 audit
r2 = random.Random(3); ok = [1, 1, 1, 1, 0, 1]
for j in range(6):
    px, py = XS[3] + 5.3 + (j % 3) * 8.9, cy + 5.4 - (j // 3) * 11.2
    dot(px, py, 3.9, "white", "#E3B25C", .8, 3)
    for a, b in ((-1.3, .9), (0, 1.7), (1.3, .9), (-1.0, -.8), (1.0, -.8)):
        dot(px + a, py + b, .58, SET, SET, .1)
    for _ in range((5, 2, 8, 3, 6, 7)[j]):
        a, b = r2.uniform(-3, 3), r2.uniform(-3, 3)
        if a * a + b * b < 10.5:
            dot(px + a, py + b, .42, "#B8C2CC", lw=.1, z=4)
    g = "#00795A" if ok[j] else "#C0392B"; dot(px + 3.1, py - 3.0, 1.45, g, "white", .7, 7)
    if ok[j]:
        ax.plot([px + 2.45, px + 2.95, px + 3.8], [py - 3.05, py - 3.6, py - 2.45], color="white", lw=.9, zorder=8, solid_capstyle="round")
    else:
        for d in (1, -1):
            ax.plot([px + 2.55, px + 3.65], [py - 3 - .55 * d, py - 3 + .55 * d], color="white", lw=.9, zorder=8)
# 5 narrative
x = XS[4]
box(x + 2.5, WY + 13.4, WS[4] - 5, 23.8, "white", "#B9DCCD", .8, 1.2, 2)
ROW = [("Troponin T is very high", "E1", "#D55E00"), ("ECG shows ST depression", "E2", "#56B4E9"),
       ("Presented with chest pain", "E3", "#CC79A7"), ("High age for this cohort", "E4", "#009E73"),
       ("History of coronary disease", "E5", "#009E73")]
text(x + 4.6, WY + 34.6, "ACS risk 46% (high)", 7, weight="bold", ha="left")
for j, (s, e, c) in enumerate(ROW):
    yy = WY + 30.6 - j * 3.7
    text(x + 7.4, yy, s, 6.5, ha="left")
    box(x + WS[4] - 9.2, yy - 1.45, 5.2, 2.9, SET, SET, .3, .7, 6); text(x + WS[4] - 6.6, yy - .05, e, 6.2, "white", "bold")
    dot(x + 5.4, yy, .95, c)
text(x + WS[4] / 2, WY + 6.6, "A local language model cites only the set.\nRules check each draft for omissions,\nwrong direction and outside findings.", 6.4, SOFT, linespacing=1.3)
# loops
y = WY + WH
ax.plot([XS[3] + 15, XS[3] + 15, XS[2] + 13], [y + .2, y + 3, y + 3], color="#B9770E", lw=1.2, zorder=8)
arrow((XS[2] + 13, y + 3), (XS[2] + 13, y + .3), "#B9770E", 1.2, size=8)
text((XS[2] + XS[3]) / 2 + 14, y + 5, "not passed: search again, at most 3 audits", 6.6, "#8A5A0A")
ax.plot([XS[3] + 15, XS[3] + 15, XS[2] + 13], [WY - .2, WY - 3.6, WY - 3.6], color=SET, lw=1.6, zorder=8)
arrow((XS[2] + 13, WY - 3.6), (XS[2] + 13, WY - .3), SET, 1.6, size=9)
text((XS[2] + XS[3]) / 2 + 14, WY - 6.6, "JPS-T: at the next decision time, the search starts from the unchanged evidence of this set", 6.8, SET, "bold")
fig.savefig(OUT / "Figure_1.pdf"); fig.savefig(OUT / "Figure_1.png", dpi=300)
