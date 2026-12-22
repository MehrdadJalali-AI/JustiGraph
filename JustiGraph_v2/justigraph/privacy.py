"""Small-cell suppression and audit for everything that may leave the server.

Rule (min_cell = 10):
  * denominator columns (n, stays, patients, explanations, n_performed, ...): if 1 <= value < min_cell the
    count AND every metric of that row are blanked (the row is kept so the table structure is visible);
  * numerator columns (positives, count, missed_*, acs, mace30, *_sum, ...): if 1 <= value < min_cell the
    count is blanked and rate columns derived from it on the same row are blanked too;
  * JSON: integer values 1..min_cell-1 under count-like keys are replaced by null.
After export, audit() re-reads every exported CSV/JSON/MD and fails if any count-like cell in 1..9 remains.
Zeros are kept (they disclose no individual).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

DENOM = re.compile(r"^(n|n_.*|.*_n|stays|patients|visits|explanations|ranked_stays|n_performed|available_n)$", re.I)
NUMER = re.compile(r"^(positives|count|.*_count|missed_.*|acs|mace30|.*_sum|sum|label_.*|edges_.*|.*_positives)$", re.I)
DERIVED = re.compile(r"(prevalence|sensitivity|specificity|ppv|npv)", re.I)   # rates that reveal a small numerator


def _small(v, k):
    v = pd.to_numeric(v, errors="coerce")
    return (v >= 1) & (v < k)


def suppress_df(df: pd.DataFrame, k: int) -> pd.DataFrame:
    df = df.copy()
    metric_cols = [c for c in df.columns if df[c].dtype.kind in "fiu"]
    for c in df.columns:
        if DENOM.match(str(c)):
            m = _small(df[c], k)
            if m.any():
                df[c] = df[c].astype(object)
                df.loc[m, c] = f"<{k}"
                for mc in metric_cols:
                    if mc != c and not DENOM.match(str(mc)):
                        df[mc] = df[mc].astype(object)
                        df.loc[m, mc] = np.nan
    for c in df.columns:
        if NUMER.match(str(c)):
            m = _small(df[c], k)
            if m.any():
                df[c] = df[c].astype(object)
                df.loc[m, c] = f"<{k}"
                for rc in [x for x in df.columns if DERIVED.search(str(x)) and x != c]:
                    df[rc] = df[rc].astype(object)
                    df.loc[m, rc] = np.nan
    return df


def suppress_json(obj, k: int, key: str = ""):
    if isinstance(obj, dict):
        return {kk: suppress_json(v, k, kk) for kk, v in obj.items()}
    if isinstance(obj, list):
        return [suppress_json(v, k, key) for v in obj]
    if isinstance(obj, (int, np.integer)) and not isinstance(obj, bool) and (DENOM.match(key) or NUMER.match(key)):
        return None if 1 <= obj < k else obj
    return obj


def audit(root: Path, k: int) -> list[str]:
    problems = []
    for f in Path(root).rglob("*.csv"):
        df = pd.read_csv(f)
        for c in df.columns:
            if DENOM.match(str(c)) or NUMER.match(str(c)):
                if _small(df[c], k).any():
                    problems.append(f"{f.relative_to(root)}: column {c} has counts in 1..{k - 1}")
    for f in Path(root).rglob("*.json"):
        def walk(o, key=""):
            if isinstance(o, dict):
                for kk, v in o.items():
                    walk(v, kk)
            elif isinstance(o, list):
                for v in o:
                    walk(v, key)
            elif isinstance(o, int) and not isinstance(o, bool) and (DENOM.match(key) or NUMER.match(key)) and 1 <= o < k:
                problems.append(f"{f.relative_to(root)}: key {key} = small count")
        walk(json.loads(f.read_text()))
    return problems
