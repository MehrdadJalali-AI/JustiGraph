#!/usr/bin/env python3
"""Subgroup tables and figure from the aggregate file of subgroup_analysis.py.

    python make_subgroups.py JustiGraph_subgroups.csv

Writes generated/tab_subgroups*.tex and figures/Fig9_subgroups.pdf (evidence-graph network), and prints differences
between groups. Hidden values stay hidden ("--").
"""
import sys

import matplotlib.pyplot as plt
import pandas as pd

from make_figures import FULL, MM, style
from make_tables import HERE, HZ, table

NET, GBM = "graph_main_s11", "gbm"
GROUPS = [("sex", ["Female", "Male"]), ("age", ["18-49", "50-64", "65-79", "80+"]),
          ("race_ethnicity", ["White", "Black", "Hispanic or Latino", "Asian", "Other", "Not recorded"])]
LOW = "share_low_risk_among_acs"
REF = {"sex": "Male", "age": "65-79", "race_ethnicity": "White"}
SETS = {"test": "test set", "test_temporal": "temporal test set"}


def load(path):
    f = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {tuple(r[:7]): tuple(r[7:]) for r in f.itertuples(index=False)}


def text(v, d, pct=False):
    if v is None or v[0] == "hidden":
        return "--"
    if v[1] == "":
        return v[0]
    x = [float(a) * (100 if pct else 1) for a in v]
    if x == [0, 0, 0]:                       # no event: the bootstrap gives no interval
        return f"{0:.{d}f}"
    return f"{x[0]:.{d}f} [{x[1]:.{d}f}, {x[2]:.{d}f}]"


def name(g):
    return g.replace("-", "--") + (" years" if g[0].isdigit() else "")


def tables(f):
    for part, suffix in (("test", ""), ("test_temporal", "_temporal")):
        blocks = []
        for h in HZ:
            for att, gs in GROUPS:
                b = []
                for g in gs:
                    get = lambda m, b="performance", mod=NET, t=h: f.get((b, part, att, g, mod, t, m))  # noqa: E731
                    b.append([HZ[h], name(g), text(get("visits", mod="", t=""), 0), text(get("acs", mod="", t=""), 0),
                              text(get("auroc"), 3), "ref." if g == REF[att] else text(get(f"auroc_minus_{REF[att]}"), 3),
                              text(get("observed_to_predicted"), 2), text(get(LOW), 1, True)])
                blocks.append(b)
        table("tab_subgroups" + suffix, ["Time", "Group", "Visits", "ACS", "AUROC", "Difference in AUROC", "Observed / predicted",
                                         r"ACS below 5\% risk, \%"], blocks)
    rows = []
    for att, gs in GROUPS:
        rows.append([[name(g)] + [text(f.get(("explanations", "test", att, g, m, h, "set_size")), 1)
                                 for h in HZ for m in ("jps", "shapley_prune")] for g in gs])
    table("tab_subgroups_size", ["Group"] + [f"{HZ[h]}, {m}" for h in HZ for m in (r"\JPS", "Shapley + pruning")], rows, left=1)


def figure(f):
    style()
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 125 * MM), sharey=True, constrained_layout=True)
    lines, y = [], 0
    for att, gs in GROUPS:
        for g in gs:
            lines.append((y, att, g))
            y -= 1
        y -= 0.6
    panels = [("auroc", "AUROC", 1), ("observed_to_predicted", "Observed / predicted risk", 1), (LOW, "ACS visits below 5% risk (%)", 100)]
    for row, h in zip(axes, ("T0", "T3")):
        for ax, (m, title, k) in zip(row, panels):
            for y, att, g in lines:
                for part, dy, face in (("test", 0.16, "#0072B2"), ("test_temporal", -0.16, "white")):
                    v = f.get(("performance", part, att, g, NET, h, m))
                    if v is None or v[0] == "hidden":
                        ax.text(0.99, y + dy, "not shown", transform=ax.get_yaxis_transform(), fontsize=4.8, color="#777777",
                                va="center", ha="right")
                        continue
                    a, lo, hi = (k * float(x) for x in v)
                    ax.errorbar(a, y + dy, xerr=[[a - lo], [hi - a]], fmt="o", ms=3.2, color="#0072B2", mfc=face, elinewidth=0.9,
                                capsize=1.3, label=SETS[part] if y == 0 else None)
            if m == "observed_to_predicted":
                ax.axvline(1, color="#555555", lw=0.8, ls="--", zorder=1.5)
            ax.set_yticks([x[0] for x in lines], [x[2].replace("-", "–") for x in lines])
            ax.set_title(f"{h}: {title}")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, loc="outside lower center", ncols=2)
    fig.savefig(HERE / "figures" / "Fig9_subgroups.pdf")
    plt.close(fig)


def differences(f):
    """The groups hold different patients, so the standard errors (width of the interval / 3.92) are combined."""
    for m, att, a, b in ((LOW, "sex", "Female", "Male"), (LOW, "age", "18-49", "65-79"),
                         (LOW, "race_ethnicity", "Black", "White"), ("observed_to_predicted", "race_ethnicity", "Black", "White")):
        for mod in (NET, GBM):
            for part in SETS:
                for h in HZ:
                    v = [f[("performance", part, att, g, mod, h, m)] for g in (a, b)]
                    if any(x[0] == "hidden" for x in v):
                        continue
                    (x, lx, ux), (z, lz, uz) = (map(float, i) for i in v)
                    s = 1.96 * (((ux - lx) / 3.92) ** 2 + ((uz - lz) / 3.92) ** 2) ** 0.5
                    print(f"{m} {a} - {b} {mod} {part} {h}: {x - z:.3f} [{x - z - s:.3f}, {x - z + s:.3f}]")


if __name__ == "__main__":
    data = load(sys.argv[1])
    tables(data)
    figure(data)
    differences(data)
