"""Decision-time evidence (time-anchored, leakage-free) for the temporal evidence graph.

  * a lab value is evidence at decision time T only if storetime <= T (results not yet stored are absent)
  * history labs: sampled before ED arrival (within the lookback) and stored by T
  * vitals, home medications, comorbidities (encounters ended before arrival) and triage data come from
    the processed cohort files, which already apply charttime <= T
  * index-ECG machine measurements are evidence only if the ECG was recorded by T
"""

from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

from justigraph.common import Paths, require

HOUR = pd.Timedelta(hours=1)
ECG_MM = {"ecg_hr": None, "ecg_pr": None, "ecg_qrs": None, "ecg_qt": None, "ecg_qtc": None,
          "ecg_p_axis": None, "ecg_qrs_axis": None, "ecg_t_axis": None}


def read_csv(path, usecols=None, parse_dates=None):
    df = pd.read_csv(require(path), usecols=usecols, low_memory=False)
    for c in parse_dates or []:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def norm_icd(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace(".", "", regex=False).str.strip().str.upper()


# ----------------------------------------------------------------------------- labs
def stream_labevents(paths: Paths, itemids: list[int], subjects: np.ndarray, log: logging.Logger) -> pd.DataFrame:
    """One streaming pass over hosp/labevents.csv.gz keeping the configured items and cohort subjects."""
    cols = ["subject_id", "itemid", "charttime", "storetime", "value", "valuenum", "ref_range_upper"]
    conv = pacsv.ConvertOptions(
        include_columns=cols,
        column_types={"subject_id": pa.int64(), "itemid": pa.int64(), "charttime": pa.timestamp("s"),
                      "storetime": pa.timestamp("s"), "value": pa.string(), "valuenum": pa.float64(),
                      "ref_range_upper": pa.float64()},
        strings_can_be_null=True)
    reader = pacsv.open_csv(require(paths.hosp("labevents")),
                            read_options=pacsv.ReadOptions(block_size=64 << 20), convert_options=conv)
    items = pa.array(itemids, pa.int64())
    subj = pa.array(np.asarray(subjects, dtype=np.int64))
    kept, n = [], 0
    for batch in reader:
        n += batch.num_rows
        m = pc.and_(pc.is_in(batch.column("itemid"), value_set=items),
                    pc.is_in(batch.column("subject_id"), value_set=subj))
        sub = batch.filter(m)
        if sub.num_rows:
            kept.append(sub)
        if n % 20_000_000 < batch.num_rows:
            log.info("labevents scanned=%d kept=%d", n, sum(b.num_rows for b in kept))
    df = pa.Table.from_batches(kept).to_pandas() if kept else pd.DataFrame(columns=cols)
    for c in ("charttime", "storetime"):
        df[c] = pd.to_datetime(df[c])
    log.info("labevents done: scanned=%d kept=%d", n, len(df))
    return df


_LT = re.compile(r"^\s*(<|less than)\s*=?\s*([0-9]*\.?[0-9]+)", re.I)
_GT = re.compile(r"^\s*(>|greater than)\s*=?\s*([0-9]*\.?[0-9]+)", re.I)


def lab_values(labs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """value = valuenum; optionally parse censored text results ('<0.01' -> 0.005, '>x' -> x)."""
    labs = labs.copy()
    labs["val"] = labs["valuenum"].astype(float)
    labs["censored"] = 0
    if cfg["labs"]["parse_censored"] and "value" in labs:
        miss = labs["val"].isna() & labs["value"].notna()
        txt = labs.loc[miss, "value"].astype(str)
        lt = txt.str.extract(_LT)[1].astype(float)
        gt = txt.str.extract(_GT)[1].astype(float)
        labs.loc[lt.dropna().index, "val"] = 0.5 * lt.dropna()
        labs.loc[lt.dropna().index, "censored"] = -1
        labs.loc[gt.dropna().index, "val"] = gt.dropna()
        labs.loc[gt.dropna().index, "censored"] = 1
    item2name = {i: n for n, ids in cfg["labs"]["items"].items() for i in ids}
    labs["item"] = labs["itemid"].map(item2name)
    return labs


# ----------------------------------------------------------------------------- ECG
def ecg_measurements(paths: Paths, study_ids: np.ndarray, sentinel: float) -> pd.DataFrame:
    cols = ["study_id", "rr_interval", "p_onset", "qrs_onset", "qrs_end", "t_end", "p_axis", "qrs_axis", "t_axis"]
    mm = read_csv(paths.raw_ecg / "machine_measurements.csv", usecols=cols)
    mm = mm[mm["study_id"].isin(study_ids)].drop_duplicates("study_id")
    num = mm[cols[1:]].apply(pd.to_numeric, errors="coerce")
    num = num.mask(num.abs() >= sentinel)
    rr = num["rr_interval"].where(num["rr_interval"] > 0)
    out = pd.DataFrame({"study_id": mm["study_id"].to_numpy()})
    out["ecg_hr"] = (60000.0 / rr).to_numpy()
    out["ecg_pr"] = (num["qrs_onset"] - num["p_onset"]).to_numpy()
    out["ecg_qrs"] = (num["qrs_end"] - num["qrs_onset"]).to_numpy()
    out["ecg_qt"] = (num["t_end"] - num["qrs_onset"]).to_numpy()
    out["ecg_qtc"] = (out["ecg_qt"] / np.sqrt(rr.to_numpy() / 1000.0))
    out["ecg_p_axis"] = num["p_axis"].to_numpy()
    out["ecg_qrs_axis"] = num["qrs_axis"].to_numpy()
    out["ecg_t_axis"] = num["t_axis"].to_numpy()
    for c in out.columns[1:]:
        out[c] = out[c].where(np.isfinite(out[c]) & (out[c].abs() < 5000))
    return out


def ecg_tool_flags(paths: Paths) -> pd.DataFrame | None:
    if not paths.ecg_tools.exists():
        return None
    t = pd.read_parquet(paths.ecg_tools)
    keep = {"ste_flag": "ecg_ste", "std_flag": "ecg_std", "stmt_lbbb_or_paced": "ecg_lbbb_paced"}
    cols = ["study_id"] + [c for c in keep if c in t]
    return t[cols].rename(columns=keep).drop_duplicates("study_id")


# ----------------------------------------------------------------------------- state
def state_table(c: pd.DataFrame, labs: pd.DataFrame, D: str, paths: Paths, cfg: dict,
                ecgmm: pd.DataFrame, tools: pd.DataFrame | None) -> pd.DataFrame:
    """One row per stay: features available at decision time D (+ dt__<feature> hours before D)."""
    static = pd.read_parquet(paths.prev / f"static_{D}.parquet")
    st = c[["stay_id"]].merge(static, on="stay_id", how="left")

    # labs (own stream: includes censored values and additional items)
    look = pd.Timedelta(days=cfg["labs"]["history_lookback_days"])
    j = c[["stay_id", "subject_id", "t_arr", D]].merge(labs, on="subject_id")
    j = j[j["val"].notna() & j["storetime"].notna() & (j["storetime"] <= j[D])
          & (j["charttime"] >= j["t_arr"] - look)]
    j = j.assign(dt=(j[D] - j["storetime"]).dt.total_seconds() / 3600.0,
                 hist=(j["charttime"] < j["t_arr"]))
    last = j.sort_values("storetime").groupby(["stay_id", "hist", "item"]).tail(1)
    for hist, prefix in ((False, "lab_"), (True, "hist_")):
        sub = last[last["hist"] == hist]
        val = sub.pivot(index="stay_id", columns="item", values="val").add_prefix(prefix)
        st = st.merge(val, left_on="stay_id", right_index=True, how="left")
        if not hist:
            dt = sub.pivot(index="stay_id", columns="item", values="dt").add_prefix("dt__" + prefix)
            st = st.merge(dt, left_on="stay_id", right_index=True, how="left")

    # vitals (event table, charttime <= D)
    ev = pd.read_parquet(paths.prev / f"events_{D}.parquet", columns=["stay_id", "item", "value", "dt_hours", "source"])
    ev = ev[ev["source"] == "vital"].sort_values("dt_hours").groupby(["stay_id", "item"]).head(1)
    st = st.merge(ev.pivot(index="stay_id", columns="item", values="value"), left_on="stay_id",
                  right_index=True, how="left")
    st = st.merge(ev.pivot(index="stay_id", columns="item", values="dt_hours").add_prefix("dt__"),
                  left_on="stay_id", right_index=True, how="left")

    # index ECG (only if recorded by D)
    e = c[["stay_id", "index_study_id", "t_ecg_index", D]].merge(ecgmm, left_on="index_study_id",
                                                                 right_on="study_id", how="left")
    ok = (e["t_ecg_index"] <= e[D]).to_numpy()
    for col in ECG_MM:
        st[col] = np.where(ok, e[col].to_numpy(dtype=float), np.nan)
        st["dt__" + col] = np.where(ok, ((e[D] - e["t_ecg_index"]).dt.total_seconds() / 3600).to_numpy(), np.nan)
    if tools is not None:
        e2 = c[["stay_id", "index_study_id"]].merge(tools, left_on="index_study_id", right_on="study_id", how="left")
        for col in [x for x in tools.columns if x != "study_id"]:
            st[col] = np.where(ok, e2[col].to_numpy(dtype=float), np.nan)
    return st


