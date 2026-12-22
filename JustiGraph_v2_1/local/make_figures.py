#!/usr/bin/env python
"""Publication figures and LaTeX tables from the AGGREGATE export (run on your own computer, not the server).

    python local/make_figures.py JustiGraph_v2_1_Results_<date>.zip   [--out figures_paper]

Only the exported aggregate tables are read, so figures can be restyled and re-made at any time without
touching the server. Output: vector PDFs (+ 300-dpi PNGs) sized for two-column journals and LaTeX tables.
"""

from __future__ import annotations

import argparse
import tempfile
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MM = 1 / 25.4
FULL, HALF = 180 * MM, 88 * MM
# Okabe-Ito palette; the proposed method is the dark blue, drawn on top and thicker
METHODS = {
    "jps_t": ("JPS-T (ours)", "#0072B2"), "jps": ("JPS (ours, no temporal)", "#56B4E9"),
    "jps_v1": ("Point certificate (v1)", "#000000"),
    "shapley": ("Shapley", "#E69F00"), "shapley_prune": ("Shapley + pruning", "#A65E00"), "ig": ("Integrated gradients", "#009E73"),
    "toe": ("Tree-of-Evidence, native stop", "#8C564B"), "toe_prune": ("Tree-of-Evidence + certificate", "#7F3C8D"),
    "occlusion": ("Occlusion", "#CC79A7"), "maskopt": ("Mask optimisation", "#D55E00"),
    "attention": ("Attention", "#F0E442"), "random": ("Random", "#999999"),
}
ORDER = list(METHODS)
COND = {"certified": ("Certified set (ours)", "#0072B2"), "shapley_cert": ("Shapley, own certified size", "#E69F00"),
        "shapley_prune": ("Shapley + pruning", "#A65E00"), "shapley_topk": ("Shapley, size of ours", "#CC79A7"),
        "free": ("Free narrative", "#999999")}
HZ = {"T0": "T0 (ECG + 5 min)", "T1": "T1 (arrival + 1 h)", "T3": "T3 (arrival + 3 h)"}


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Inter", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2, "pdf.fonttype": 42,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.constrained_layout.h_pad": 0.06})


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)


def label(ax, s):
    ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def dot_ci(ax, df, cats, colors, labels, xcol="mean"):
    y = np.arange(len(cats))[::-1]
    for yi, c in zip(y, cats):
        r = df[df["method"] == c]
        if r.empty:
            continue
        r = r.iloc[0]
        if pd.isna(r[xcol]):                       # suppressed: fewer than 10 visits behind the rate
            ax.annotate("n < 10", (0.02, yi), xycoords=("axes fraction", "data"), fontsize=5, va="center",
                        color="#777777")
            continue
        ax.errorbar(r[xcol], yi, xerr=[[r[xcol] - r["lo"]], [r["hi"] - r[xcol]]], fmt="o", ms=3.5,
                    color=colors[c], ecolor=colors[c], elinewidth=1, capsize=1.5)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[c] for c in cats])
    ax.grid(axis="y", visible=False)


def fig_discrimination(T, out):
    f = T / "discrimination.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    g = d[d.model.str.match(r"graph_main_s\d+$")].groupby(["horizon", "split"])[["auroc", "auprc"]].mean().reset_index()
    base = d[d.model.isin(["gbm", "logreg"])]
    first = d[d.model.str.match(r"graph_main_s\d+$")].model.iloc[0]
    gci = d[d.model == first]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 55 * MM), layout="constrained")
    models = [("Evidence-graph network", "#0072B2", gci), ("Gradient boosting", "#E69F00", base[base.model == "gbm"]),
              ("Logistic regression", "#999999", base[base.model == "logreg"])]
    for ax, met, lab in zip(axes, ["auprc", "auroc"], ["AUPRC", "AUROC"]):
        for k, (name, col, dd) in enumerate(models):
            for j, sp in enumerate(["test", "test_temporal"]):
                r = dd[dd.split == sp].set_index("horizon").reindex(["T0", "T1", "T3"])
                x = np.arange(3) + (k - 1) * 0.22 + (0.07 if j else -0.07)
                ax.errorbar(x, r[met], yerr=[r[met] - r[met + "_lo"], r[met + "_hi"] - r[met]], fmt="o" if j == 0 else "s",
                            mfc=col if j == 0 else "white", color=col, ms=3, capsize=1.2, elinewidth=0.9,
                            label=f"{name} ({'random' if j == 0 else 'temporal'} test)")
        ax.set_xticks(range(3))
        ax.set_xticklabels([HZ[h] for h in ["T0", "T1", "T3"]])
        ax.set_ylabel(lab)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="outside lower center", ncol=3, frameon=False)
    label(axes[0], "a")
    label(axes[1], "b")
    del g
    save(fig, out, "Fig2_discrimination")


def fig_curves(F, out):
    f = F / "curves.csv"
    if not f.exists():
        return
    c = pd.read_csv(f)
    hs = [h for h in ["T0", "T1", "T3"] if h in set(c.horizon)]
    fig, axes = plt.subplots(2, len(hs), figsize=(FULL, 95 * MM), sharex=True, layout="constrained")
    axes = np.atleast_2d(axes)
    for j, h in enumerate(hs):
        for m in ORDER[::-1]:
            g = c[(c.horizon == h) & (c.method == m)]
            if g.empty or m == "toe_prune":                        # same ranking, hence same curve, as toe
                continue
            lw, z = (2.0, 5) if m in ("jps", "jps_t") else (1.0, 2)
            for i, (mean, se) in enumerate([("ins_gap_mean", "ins_gap_se"), ("del_path_mean", "del_path_se")]):
                ax = axes[i, j]
                ax.plot(g.frac, g[mean], color=METHODS[m][1], lw=lw, zorder=z,
                        label=METHODS[m][0].split(",")[0] if m == "toe" else METHODS[m][0])
                ax.fill_between(g.frac, g[mean] - 1.96 * g[se], g[mean] + 1.96 * g[se], color=METHODS[m][1],
                                alpha=0.12, lw=0, zorder=z - 1)
        axes[0, j].set_title(HZ[h])
    for ax in axes[0]:
        ax.set_xlabel("Fraction of nodes kept")
    for ax in axes[1]:
        ax.set_xlabel("Fraction of nodes removed")
    axes[0, 0].set_ylabel("|logit(kept) − logit(full)|\n(insertion, lower is better)")
    axes[1, 0].set_ylabel("Logit change toward the empty output\n(deletion, higher is better)")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_[::-1], l_[::-1], loc="outside lower center", ncol=4, frameon=False)
    label(axes[0, 0], "a")
    label(axes[1, 0], "b")
    save(fig, out, "Fig3_insertion_deletion")


def fig_size(T, out):
    f = T / "E1_fidelity.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    hs = [h for h in ["T0", "T1", "T3"] if h in set(d.horizon)]
    fig, axes = plt.subplots(2, len(hs), figsize=(FULL, 85 * MM), sharey=True, layout="constrained")
    axes = np.atleast_2d(axes)
    cols = {m: METHODS[m][1] for m in METHODS}
    labs = {m: METHODS[m][0] for m in METHODS}
    for j, h in enumerate(hs):
        for i, (met, xl) in enumerate([("size", "Explanation size (evidence nodes)"),
                                       ("robust_rate", "Pass rate over random contexts")]):
            dd = d[(d.horizon == h) & (d.metric == met)]
            dot_ci(axes[i, j], dd, [m for m in ORDER if m in set(dd.method)], cols, labs)
            axes[i, j].set_xlabel(xl)
        axes[0, j].set_title(HZ[h])
    label(axes[0, 0], "a")
    label(axes[1, 0], "b")
    save(fig, out, "Fig4_size_fidelity")


def fig_temporal(T, out):
    f = T / "E2_temporal.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    pairs = list(dict.fromkeys(d.pair))
    fig, axes = plt.subplots(1, 2 * len(pairs), figsize=(FULL, 55 * MM), sharey=True, layout="constrained")
    cols = {m: METHODS[m][1] for m in METHODS}
    labs = {m: METHODS[m][0] for m in METHODS}
    k = 0
    for p in pairs:
        for met, xl in [("jaccard", "Jaccard\n(higher = more consistent)"), ("drift_unchanged", "Drift on\nunchanged evidence")]:
            dd = d[(d.pair == p) & (d.metric == met)]
            dot_ci(axes[k], dd, [m for m in ORDER if m in set(dd.method)], cols, labs)
            axes[k].set_title(p.replace("->", " → "))
            axes[k].set_xlabel(xl)
            k += 1
    label(axes[0], "a")
    save(fig, out, "Fig5_temporal_consistency")


def fig_stability(T, out):
    f = T / "E3_stability.csv"
    if not f.exists():
        return
    d = pd.read_csv(f).rename(columns={"jaccard": "mean"})
    kinds = list(dict.fromkeys(d.kind))
    hs = [h for h in ["T0", "T1", "T3"] if h in set(d.horizon)]
    fig, axes = plt.subplots(len(kinds), len(hs), figsize=(FULL, 45 * MM * len(kinds)), sharey=True, sharex=True, layout="constrained")
    axes = np.atleast_2d(axes)
    cols = {m: METHODS[m][1] for m in METHODS}
    labs = {m: METHODS[m][0] for m in METHODS}
    for i, kd in enumerate(kinds):
        for j, h in enumerate(hs):
            dd = d[(d.kind == kd) & (d.horizon == h)]
            dot_ci(axes[i, j], dd, [m for m in ORDER if m in set(dd.method)], cols, labs)
            axes[i, j].set_title(f"{HZ[h]} — {kd.replace('_', ' ')}")
            axes[i, j].set_xlabel("Jaccard similarity of explanations")
    save(fig, out, "Fig6_stability")


def fig_removal(T, out):
    f = T / "E4_removal_training.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    meths = [m for m in ORDER if m in set(d.method)]
    hs = [h for h in ["T0", "T1", "T3"] if h in set(d.horizon)]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 55 * MM), layout="constrained")
    for ax, met, yl in zip(axes, ["size", "auc_del_path"], ["Explanation size", "Deletion AUC (toward empty)"]):
        x = np.arange(len(meths) * len(hs))
        for k, (mod, hatch) in enumerate([("removal_aware", ""), ("no_removal_training", "////")]):
            vals = [d[(d.model == mod) & (d.method == m) & (d.horizon == h)][met].mean() for h in hs for m in meths]
            colors = [METHODS[m][1] for h in hs for m in meths]
            ax.bar(x + (k - 0.5) * 0.38, vals, 0.38, color=colors, hatch=hatch, edgecolor="white", lw=0.3,
                   label="removal-aware training" if k == 0 else "standard training")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{METHODS[m][0].split(' (')[0]}\n{h}" for h in hs for m in meths], fontsize=5.5)
        ax.set_ylabel(yl)
    axes[0].legend(frameon=False)
    label(axes[0], "a")
    label(axes[1], "b")
    save(fig, out, "Fig7_removal_aware_training")


def fig_narratives(T, out):
    f = T / "E5_narratives.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    mets = [("draft_narrative_sufficient", "Sufficient,\nfirst draft"), ("final_narrative_sufficient", "Sufficient,\nfinal"),
            ("rejected_first", "First draft\nrejected"), ("draft_direction_error", "Direction error,\nfirst draft"),
            ("draft_unsupported_mention", "Outside mention,\nfirst draft"), ("repaired", "Repaired from\ndescriptions")]
    mets = [m for m in mets if m[0] in set(d.metric)]
    hs = list(dict.fromkeys(d.horizon))
    fig, axes = plt.subplots(len(hs), len(mets), figsize=(FULL, 40 * MM * len(hs)), sharey=True, layout="constrained")
    axes = np.atleast_2d(axes)
    cols = {c: COND[c][1] for c in COND}
    labs = {c: COND[c][0] for c in COND}
    for i, h in enumerate(hs):
        for j, (m, t) in enumerate(mets):
            dd = d[(d.horizon == h) & (d.metric == m)].rename(columns={"condition": "method"})
            dot_ci(axes[i, j], dd, list(COND), cols, labs)       # same rows in every panel (shared axis)
            axes[i, j].set_xlim(-0.05, 1.05)
            axes[i, j].set_title(t if i == 0 else "")
        axes[i, 0].set_ylabel(HZ.get(h, h))
    save(fig, out, "Fig8_narratives")


def latex(T, out):
    f = T / "E1_fidelity.csv"
    if f.exists():
        d = pd.read_csv(f)
        rows = []
        for (h, m), g in d.groupby(["horizon", "method"]):
            r = {"Horizon": h, "Method": METHODS.get(m, (m,))[0]}
            for met, lab in [("size", "Size"), ("size_frac", "Size frac."), ("certified", "Certified"),
                             ("robust_rate", "Pass rate"), ("comp_gap", "Removal effect"), ("auc_ins", "Ins. AUC"),
                             ("auc_del_path", "Del. AUC"), ("sec", "s/visit")]:
                x = g[g.metric == met]
                if len(x):
                    x = x.iloc[0]
                    r[lab] = f"{x['mean']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]" if met != "sec" else f"{x['mean']:.3f}"
            rows.append(r)
        t = pd.DataFrame(rows)
        t["o"] = t["Method"].map({METHODS[m][0]: i for i, m in enumerate(ORDER)})
        t.sort_values(["Horizon", "o"]).drop(columns="o").to_latex(out / "Table_E1_fidelity.tex", index=False,
                                                                    escape=True)
    for name in ["E1_calibration", "E1_matched_size", "E1_E2_direct", "E2_temporal", "E5_narratives", "discrimination"]:
        f = T / f"{name}.csv"
        if f.exists():
            pd.read_csv(f).round(3).to_latex(out / f"Table_{name}.tex", index=False, escape=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("export", help="JustiGraph_v2_1_Results_<date>.zip or its unzipped folder")
    ap.add_argument("--out", default="figures_paper")
    a = ap.parse_args()
    src = Path(a.export)
    if src.suffix == ".zip":
        tmp = Path(tempfile.mkdtemp())
        zipfile.ZipFile(src).extractall(tmp)
        src = next(tmp.iterdir())
    T, F = src / "tables", src / "figdata"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    for fn in (fig_discrimination, fig_curves, fig_size, fig_temporal, fig_stability, fig_removal, fig_narratives):
        fn(T if fn is not fig_curves else F, out)
    latex(T, out)
    print("figures and tables written to", out.resolve())


if __name__ == "__main__":
    main()
