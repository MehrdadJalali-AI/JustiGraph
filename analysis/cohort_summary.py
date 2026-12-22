#!/usr/bin/env python
"""Aggregate cohort description for the JustiGraph manuscript. Run where the MIMIC-IV data are stored.

Reads cohort_final.parquet and cohort_flow.csv (read-only) and writes ONE new file with aggregates:

    python cohort_summary.py --out JustiGraph_cohort_summary.csv

Counts from 1 to 9 (visits or patients) are hidden, and so are the values in this file from which such a
count could be found by subtraction. No patient-level data are written. Existing files are not overwritten.
"""
import argparse
from pathlib import Path

import pandas as pd

MIN_CELL = 10
SPLITS = ["train", "val", "calib", "select", "test", "test_temporal"]
STEPS = {1: "Adult ED visits with a recorded disposition", 2: "ECG within -30 to +120 min of arrival",
         3: "Chest-pain complaint or early troponin", 4: "More than 6 h after the previous visit",
         5: "Index ECG passed the quality check"}


def pair(k, n):
    """Count and its percentage; hidden if the count or its complement is 1..9."""
    k, n = int(k), int(n)
    if 0 < k < MIN_CELL or 0 < n - k < MIN_CELL:
        return f"<{MIN_CELL} or >{n - MIN_CELL}"
    return f"{k} ({100 * k / max(n, 1):.1f}%)"


def describe(g):
    n, t0, t1 = len(g), g["T0"], g["T1"]
    age = g["age"]
    delay = (g["t_ecg_index"] - g["t_arr"]).dt.total_seconds() / 60
    out = {"Visits": n, "Patients": g["subject_id"].nunique(), "ACS": pair(g["label_acs"].sum(), n),
           "Age, median [IQR]": f"{age.median():.0f} [{age.quantile(.25):.0f}-{age.quantile(.75):.0f}]",
           "Female": pair((g["sex"] == "F").sum(), n),
           "Entered by troponin only": pair((~g["cc_chest_pain"].astype(bool)).sum(), n),
           "Minutes from arrival to index ECG, median [IQR]":
               f"{delay.median():.0f} [{delay.quantile(.25):.0f}-{delay.quantile(.75):.0f}]",
           "T0 later than T1": pair((t0 > t1).sum(), n),
           "Left ED before T3": pair((g["outtime"] < g["T3"]).sum(), n)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", default="~/justigraph/data/processed/main")
    ap.add_argument("--out", default="JustiGraph_cohort_summary.csv")
    a = ap.parse_args()
    src, out = Path(a.processed).expanduser(), Path(a.out).expanduser()
    if out.exists():
        raise SystemExit(f"{out} exists already; choose another --out")

    c = pd.read_parquet(src / "cohort_final.parquet")
    if c.groupby("subject_id")["split"].nunique().max() > 1:
        raise SystemExit("a patient appears in more than one split")
    desc = {}
    for s in ["all"] + SPLITS:
        g = c if s == "all" else c[c["split"] == s]
        if len(g) < MIN_CELL or g["subject_id"].nunique() < MIN_CELL:
            raise SystemExit(f"split {s} has fewer than {MIN_CELL} visits or patients")
        desc[s] = describe(g)
    for item in desc["all"]:            # a hidden split could be recovered from the total: hide the total too
        if any(str(desc[s][item]).startswith("<") for s in SPLITS):
            desc["all"][item] = "hidden"
    rows = [("split", s, k, v) for s, d in desc.items() for k, v in d.items()]

    for name, part in (("temporal test", c["split"] == "test_temporal"), ("other sets", c["split"] != "test_temporal")):
        share = 100 * c.loc[part, "anchor_year_group"].value_counts(normalize=True).sort_index()
        for group, v in share.items():  # whole percentages only: small counts cannot be recovered
            rows.append(("anchor year group", str(group), f"Share of visits in {name}", "<1%" if v < 1 else f"{v:.0f}%"))

    flow = pd.read_csv(src / "cohort_flow.csv")
    flow = flow.assign(k=flow["step"].str.extract(r"^(\d)")[0].astype(int)).drop_duplicates("k", keep="last")
    flow = flow.sort_values("k", ascending=False)
    for unit, item in (("stays", "Visits"), ("patients", "Patients")):
        shown, block = None, []
        for k, v in zip(flow["k"], flow[unit].astype(int)):    # from the last step back
            if shown is not None and 0 < v - shown < MIN_CELL:
                v = "hidden (fewer than 10 removed later)"
            else:
                shown = v
            block.append(("flow", STEPS.get(k, f"step {k}"), item, v))
        rows += block[::-1]

    pd.DataFrame(rows, columns=["block", "group", "item", "value"]).to_csv(out, index=False)
    print(pd.read_csv(out).to_string(index=False))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
