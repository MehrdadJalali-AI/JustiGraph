#!/usr/bin/env python3
"""Fills the manuscript tables from the AGGREGATE exports of v2.1.

    python make_tables.py JustiGraph_v2_1_Results_<date>.zip --temporal JustiGraph_v2_1_Temporal_Results_<date>.zip --narratives

Writes generated/tab_*.tex next to this file. Refuses an export whose privacy audit did not pass and the smoke run.
"""
import argparse
import io
import re
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
METHODS = {"jps_t": r"\JPST{} (ours)", "jps": r"\JPS{} (ours)", "jps_v1": "Point certificate", "shapley": "Shapley",
           "shapley_prune": "Shapley + pruning", "ig": "Integrated gradients", "occlusion": "Occlusion",
           "toe": "Tree-of-Evidence", "toe_prune": "Tree-of-Evidence + certificate",
           "maskopt": "Mask optimisation", "attention": "Attention", "random": "Random"}
COND = {"certified": r"\JPST{} set", "shapley_cert": "Shapley, certified size", "shapley_prune": "Shapley + pruning",
        "shapley_topk": r"Shapley, \JPST{} size", "free": "All evidence, free"}
# v2.1 columns. draft_* is the finding; the final_* errors are zero by construction and are left out on purpose
NARR = {"draft_invalid_citation": "Draft: invalid citation", "draft_uncited_claim": "Draft: claim without citation",
        "draft_evidence_omitted": "Draft: evidence omitted", "draft_unsupported_mention": "Draft: unsupported mention",
        "draft_absent_finding": "Draft: absent finding mentioned", "draft_direction_error": "Draft: direction error",
        "draft_risk_category_error": "Draft: risk-category error", "draft_narrative_sufficient": "Draft: narrative sufficient",
        "final_narrative_sufficient": "Final text: narrative sufficient", "rejected_first": "First draft rejected",
        "accepted_after_rewriting": "Accepted after rewriting", "repaired": "Repaired text"}
PAIR = {"T0->T1": r"$T_0\to T_1$", "T0->T1, T0<=T1": r"$T_0\to T_1$, in time order", "T1->T3": r"$T_1\to T_3$"}
HZ = {"T0": "$T_0$", "T1": "$T_1$", "T3": "$T_3$"}


def cell(df, ci=True, pct=False, d=2):
    """'mean [lo, hi]' of a one-row selection; an en dash if the value is missing or suppressed."""
    if df.empty:
        return "--"
    if pd.isna(df.iloc[0]["mean"]):              # suppressed; the export says on which side fewer than 10 visits are
        r = df.iloc[0]
        n = pd.to_numeric(r.get("n"), errors="coerce")       # "<10" in very small runs
        few = 100 * 9 / n if pct and pd.notna(n) else None
        if few and str(r.get("n_non_events")) == "<10":
            return rf"$\geq${100 - few:.1f}"
        if few and str(r.get("n_events")) == "<10":
            return rf"$\leq${few:.1f}"
        return "--"
    r, k, d = df.iloc[0], 100 if pct else 1, 1 if pct else d
    s = f"{r['mean'] * k:.{d}f}"
    return s + (f" [{r['lo'] * k:.{d}f}, {r['hi'] * k:.{d}f}]" if ci and pd.notna(r["lo"]) else "")


def table(name, cols, groups, left=2):
    """groups: list of row lists; a rule is drawn between groups."""
    body = "\n\\midrule\n".join("\n".join(" & ".join(r) + r" \\" for r in g) for g in groups if g)
    wide = len(cols) > 4
    (HERE / "generated").mkdir(exist_ok=True)
    (HERE / "generated" / f"{name}.tex").write_text(
        "% written by make_tables.py, do not edit\n" + (r"\resizebox{\textwidth}{!}{%" if wide else r"{\small") + "\n\\begin{tabular}{"
        + "l" * left + "r" * (len(cols) - left) + "}\n\\toprule\n" + " & ".join(cols) + " \\\\\n\\midrule\n" + body
        + "\n\\bottomrule\n\\end{tabular}}\n", encoding="utf-8")
    print("generated/" + name + ".tex")


def reader(path):
    """(csv, text) functions of an export, after the checks for the privacy audit and the smoke run."""
    z = zipfile.ZipFile(path)
    files = {n.split("/", 1)[1]: n for n in z.namelist() if "/" in n}
    text = lambda n: z.read(files[n]).decode("utf-8") if n in files else ""  # noqa: E731
    if "PASSED" not in text("PRIVACY_AUDIT.txt"):
        raise SystemExit(f"{path}: PRIVACY_AUDIT.txt does not say PASSED: nothing written")
    if re.search(r"results \(smoke", text("SUMMARY.md")):
        raise SystemExit(f"{path}: this is the smoke run: nothing written")

    def csv(n):
        n = f"tables/{n}.csv"
        if n not in files:
            print("missing in the export:", n)
            return None
        return pd.read_csv(io.StringIO(text(n)))
    return csv, text


def value(g, m, k, **a):
    return cell(g[(g["method"] == m) & (g["metric"] == k)], **a)


def fidelity(d, name):
    table(name, ["Time", "Method", "Size", "Certified", "Sufficient only", "Baseline", "Uncertified", "Pass rate",
                 "Removal effect"],
          [[[HZ[h], lab, value(g, m, "size")] + [value(g, m, k, ci=False, pct=True) for k in
             ("certified", "sufficient_only", "baseline", "uncertified", "robust_rate")] + [value(g, m, "comp_gap")]
            for m, lab in METHODS.items() if m in set(g["method"])] for h, g in d.groupby("horizon")])


def temporal(d, name):
    table(name, ["Pair", "Method", "Jaccard", "Drift", "Drift on unchanged evidence"],
          [[[PAIR[p], lab] + [value(g, m, k) for k in ("jaccard", "drift", "drift_unchanged")]
            for m, lab in METHODS.items() if m in set(g["method"])] for p, g in d.groupby("pair")])


def direct(sets):
    """Paired comparisons; sets: [(name of the test set, E1_E2_direct)]."""
    size, drift = [], []
    for name, d in sets:
        def row(at, metric, x, y, q="diff", d=d):
            return d[(d["at"] == at) & (d["metric"] == metric) & (d["method_a"] == x) & (d["method_b"] == y)
                     & (d["quantity"] == q)]
        for y in ("shapley_prune", "toe_prune"):
            g = []
            for h in HZ:
                r = row(h, "size", "jps", y)
                g.append([name, HZ[h], METHODS[y], f"{r.iloc[0]['mean_a']:.1f}", f"{r.iloc[0]['mean_b']:.1f}", cell(r)]
                         + [cell(row(h, "size", "jps", y, "share_" + q), ci=False, pct=True)
                            for q in ("smaller", "equal", "larger")])
            size.append(g)
        g = []
        for at in PAIR:
            for y in ("shapley_prune", "shapley", "toe_prune"):
                r = row(at, "drift_unchanged", "jps_t", y)
                g.append([name, PAIR[at], METHODS[y], f"{r.iloc[0]['mean_a']:.3f}", f"{r.iloc[0]['mean_b']:.3f}", cell(r, d=3)])
        drift.append(g)
    table("tab_direct_size", ["Test set", "Time", "Compared with", r"\JPS", "Other", "Difference", "Smaller", "Equal",
                              "Larger"], size, left=3)
    table("tab_direct_drift", ["Test set", "Pair", "Compared with", r"\JPST", "Other", "Difference"], drift, left=3)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("export", help="JustiGraph_v2_1_Results_<date>.zip")
    ap.add_argument("--temporal", help="JustiGraph_v2_1_Temporal_Results_<date>.zip")
    ap.add_argument("--narratives", action="store_true", help="also write the E5 table (v2.1 export only)")
    a = ap.parse_args()
    csv, text = reader(a.export)

    d = csv("discrimination")
    if d is not None:
        first = d[d["model"].str.match(r"graph_main_s\d+$")]["model"].iloc[0]
        models = {first: "Evidence-graph network", "gbm": "Gradient boosting", "logreg": "Logistic regression"}

        def v(g, m, s, k):
            r = g[(g["model"] == m) & (g["split"] == s)].rename(columns={k: "mean", k + "_lo": "lo", k + "_hi": "hi"})
            return cell(r, d=3)
        table("tab_discrimination", ["Time", "Model", "AUROC, test", "AUROC, temporal", "AUPRC, test", "AUPRC, temporal",
                                     "Brier, test"],
              [[[HZ[h], lab, v(g, m, "test", "auroc"), v(g, m, "test_temporal", "auroc"), v(g, m, "test", "auprc"),
                 v(g, m, "test_temporal", "auprc"), v(g, m, "test", "brier")] for m, lab in models.items()]
               for h, g in d.groupby("horizon")])
    d = csv("E1_fidelity")
    if d is not None:
        fidelity(d, "tab_fidelity")
    d = csv("E2_temporal")
    if d is not None:
        temporal(d, "tab_temporal")
    if a.temporal:                               # E1 and E2 on the temporal test set, and the paired comparisons of both
        csv2, text2 = reader(a.temporal)
        if text2("certificate.json") != text("certificate.json"):
            raise SystemExit("the two exports used different certificates")
        fidelity(csv2("E1_fidelity"), "tab_fidelity_temporal")
        temporal(csv2("E2_temporal"), "tab_temporal_temporal")
        direct([("Test", csv("E1_E2_direct")), ("Temporal", csv2("E1_E2_direct"))])
    d = csv("E5_narratives") if a.narratives else None
    if d is not None:
        if not set(d["metric"]) & {"draft_direction_error"}:
            raise SystemExit("E5 of version 2 must not be used: its detectors for direction and mentions were faulty")
        table("tab_narratives", ["Time", "Measure", *COND.values()],
              [[[HZ[h], lab] + [cell(g[(g["condition"] == c) & (g["metric"] == k)], pct=True) for c in COND]
                for k, lab in NARR.items() if k in set(g["metric"])] for h, g in d.groupby("horizon")])
    d = csv("E1_calibration")
    if d is not None:
        table("tab_calibration", ["Time", "Method", r"$\eps$", "$p$", "Median size", "Mean size", "Certified (\\%)", "Chosen"],
              [[[HZ[r.horizon], METHODS[r.method], f"{r.epsilon_logit:g}", f"{r.robust_p:g}", f"{r.size_median:g}",
                 f"{r.size_mean:.1f}", "--" if pd.isna(r.certified_rate) else f"{100 * r.certified_rate:.0f}",
                 "yes" if r.chosen else ""] for r in g.itertuples()]
               for _, g in d.groupby(["epsilon_logit", "robust_p"], sort=False)])
    d = csv("E1_matched_size")
    if d is not None:
        def v(g, m, k):
            return cell(g[(g["method"] == m) & (g["metric"] == k)])
        table("tab_matched", ["Time", "Method", "Pass rate", "Gap of the set alone", "Removal effect"],
              [[[HZ[h], lab] + [v(g, m, k) for k in ("m_robust_rate", "m_suff_gap", "m_comp_gap")]
                for m, lab in METHODS.items() if m in set(g["method"])] for h, g in d.groupby("horizon")])
    d = csv("calibration_deciles")
    if d is not None:                            # deciles 1-3 are merged: alone, some rest on fewer than 10 ACS visits
        d = d[d["model"].str.match(r"graph_main_s\d+$")].copy()
    if d is not None and not pd.api.types.is_numeric_dtype(d["decile"]):      # v2.1: ranges merged on the server
        table("tab_deciles", ["Time", "Decile", "Predicted", "Observed"],
              [[[HZ[h], str(r.decile).replace("-", "--"), f"{100 * r.mean_pred:.1f}",
                 "--" if pd.isna(r.obs_rate) else f"{100 * r.obs_rate:.1f}"] for r in g.itertuples()]
               for h, g in d.groupby("horizon")])
    elif d is not None:
        d["bin"] = d["decile"].clip(lower=3)
        d["ev"], d["pr"] = (d["obs_rate"] * d["n"]).round(), d["mean_pred"] * d["n"]
        q = d.groupby(["bin", "horizon"])[["n", "ev", "pr"]].sum()
        if q["ev"].between(1, 9).any():
            raise SystemExit("calibration: a cell still rests on fewer than 10 ACS visits")
        hs = sorted(d["horizon"].unique())
        table("tab_deciles", ["Decile", ""] + [f"{HZ[h]}, {w}" for h in hs for w in ("predicted", "observed")],
              [[["1--3" if b == 3 else str(b), ""] + [f"{100 * q.loc[(b, h), c] / q.loc[(b, h), 'n']:.1f}"
                                                   for h in hs for c in ("pr", "ev")]
                for b in sorted(d["bin"].unique())]])
    if text("certificate.json"):
        print("certificate used:", " ".join(text("certificate.json").split()))


if __name__ == "__main__":
    main()
