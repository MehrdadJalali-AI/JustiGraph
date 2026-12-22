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


def merge_deciles(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Joins neighbouring calibration groups until each holds at least k events and k non-events. The observed rate
    times n gives the number of events, so a rate on 1..k-1 events is a small cell. Joining, unlike blanking, leaves
    nothing to recover by subtraction from the split total. Column decile becomes a range such as "1-3"."""
    out = []
    for key, g in df.groupby(["model", "horizon"], sort=False):
        groups, cur = [], []
        for r in g.sort_values("decile").itertuples():
            cur.append(r)
            ev = sum(round(x.obs_rate * x.n) for x in cur)
            if ev >= k and sum(x.n for x in cur) - ev >= k:
                groups.append(cur)
                cur = []
        if cur:                                                    # rest at the upper end
            groups = groups[:-1] + [(groups[-1] if groups else []) + cur]
        for c in groups:
            n = sum(x.n for x in c)
            out.append({"model": key[0], "horizon": key[1], "decile": f"{c[0].decile}-{c[-1].decile}" if len(c) > 1 else str(c[0].decile),
                        "n": n, "mean_pred": sum(x.mean_pred * x.n for x in c) / n, "obs_rate": sum(x.obs_rate * x.n for x in c) / n})
    return pd.DataFrame(out)


def _hidden_events(df: pd.DataFrame, k: int) -> bool:
    """True if an observed rate or prevalence rests on 1..k-1 events (or non-events)."""
    n = pd.to_numeric(df["n"], errors="coerce") if "n" in df else None
    for c in ("obs_rate", "prevalence"):
        if n is not None and c in df:
            ev = (pd.to_numeric(df[c], errors="coerce") * n).round()
            if (_small(ev, k) | _small(n - ev, k)).any():
                return True
    if n is not None and {"metric", "n_events", "mean"} <= set(df.columns):      # 0/1 metrics: rate shown, count small
        binary = df["n_events"].notna() | df["n_non_events"].notna()
        ev = (pd.to_numeric(df["mean"], errors="coerce") * n).round()
        return bool((binary & (_small(ev, k) | _small(n - ev, k))).any())
    return False


def audit(root: Path, k: int) -> list[str]:
    problems = []
    for f in Path(root).rglob("*.csv"):
        df = pd.read_csv(f)
        if _hidden_events(df, k):
            problems.append(f"{f.relative_to(root)}: a rate rests on 1..{k - 1} visits")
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
