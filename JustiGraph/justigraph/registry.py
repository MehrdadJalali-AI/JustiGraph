"""Concept vocabulary of the temporal evidence graph: (feature, value bin) nodes with node types.
Bins are quantiles fit on the TRAIN split only."""

from __future__ import annotations

import numpy as np
import pandas as pd

HIST_DT = 720.0          # history labs: fixed age (30 days) on the time encoding


def feature_type(name: str) -> str:
    if name in ("age", "sex_male") or name.startswith("arrival_"):
        return "demographic"
    if name == "acuity":
        return "triage"
    if name.startswith("triage_") or name.startswith("vital_"):
        return "vital"
    if name.startswith("cc_"):
        return "complaint"
    if name.startswith("hx_"):
        return "disease"
    if name.startswith("med_") or name == "medrecon_done":
        return "medication"
    if name.startswith("lab_"):
        return "lab"
    if name.startswith("hist_"):
        return "labhist"
    if name.startswith("ecg_"):
        return "ecg"
    return "other"


TYPES = ["pad", "demographic", "triage", "vital", "complaint", "disease", "medication", "lab", "labhist",
         "ecg", "other"]



class Registry:
    """Feature -> concept ids, quantile edges, normal bin and per-bin representative values."""

    def __init__(self, features: list[dict]):
        self.features = features
        self.by_name = {f["name"]: i for i, f in enumerate(features)}
        n = 1 + sum(f["n_bins"] for f in features)
        self.n_concepts = n
        self.concept_type = np.zeros(n, np.int64)
        self.concept_feature = np.full(n, -1, np.int64)
        self.concept_bin = np.full(n, -1, np.int64)
        for i, f in enumerate(features):
            sl = slice(f["offset"], f["offset"] + f["n_bins"])
            self.concept_type[sl] = TYPES.index(f["type"])
            self.concept_feature[sl] = i
            self.concept_bin[sl] = np.arange(f["n_bins"])

    @classmethod
    def fit(cls, train_values: dict[str, np.ndarray], n_bins: int) -> "Registry":
        feats, off = [], 1
        for name, v in train_values.items():
            v = v[np.isfinite(v)]
            if len(v) == 0:
                continue
            binary = set(np.unique(v)).issubset({0.0, 1.0})
            if binary:
                if (v == 1).sum() == 0:
                    continue
                f = dict(name=name, type=feature_type(name), binary=True, edges=[], n_bins=1, normal_bin=-1,
                         bin_values=[1.0])
            else:
                edges = np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)[1:-1]))
                b = np.searchsorted(edges, v, side="right")
                nb = len(edges) + 1
                vals = [float(np.median(v[b == k])) if (b == k).any() else float("nan") for k in range(nb)]
                normal = int(np.searchsorted(edges, np.median(v), side="right"))
                f = dict(name=name, type=feature_type(name), binary=False, edges=edges.tolist(), n_bins=nb,
                         normal_bin=normal, bin_values=vals)
            f["offset"] = off
            off += f["n_bins"]
            feats.append(f)
        return cls(feats)

    def to_json(self):
        return {"features": self.features}

    @classmethod
    def from_json(cls, d):
        return cls(d["features"])

    def bin_of(self, name: str, values: np.ndarray) -> np.ndarray:
        """Bin index per value (-1 = missing / absent)."""
        f = self.features[self.by_name[name]]
        values = np.asarray(values, float)
        out = np.full(len(values), -1, np.int64)
        ok = np.isfinite(values)
        if f["binary"]:
            out[ok & (values == 1)] = 0
        else:
            out[ok] = np.searchsorted(np.asarray(f["edges"]), values[ok], side="right")
        return out

    def concept(self, name: str, bins: np.ndarray) -> np.ndarray:
        f = self.features[self.by_name[name]]
        return np.where(bins >= 0, f["offset"] + bins, 0)




def train_values(stays: pd.DataFrame, state: pd.DataFrame) -> dict:
    tr = stays.loc[stays["split"] == "train", ["stay_id"]]
    st = tr.merge(state, on="stay_id", how="left")
    return {c: st[c].to_numpy(dtype=float) for c in st.columns if c != "stay_id" and not c.startswith("dt__")}


def merge_values(dicts: list[dict]) -> dict:
    out: dict = {}
    for d in dicts:
        for k, v in d.items():
            out[k] = np.concatenate([out.get(k, np.array([])), v])
    return out


def encode_horizon(stays: pd.DataFrame, state: pd.DataFrame, reg: Registry, max_tokens: int, log) -> dict:
    """Evidence tokens of every stay at one horizon.

    tokens: concept id (feature x bin), feature index (identity of the evidence item across horizons),
    hours since the evidence became available (history labs: fixed 30 days), and a tabular copy for the
    non-graph baselines (one column per registry feature, NaN if absent)."""
    st = stays[["stay_id"]].merge(state, on="stay_id", how="left")
    N = len(st)
    cids, fids, dts = [], [], []
    for fi, f in enumerate(reg.features):
        name = f["name"]
        if name not in st:
            continue
        b = reg.bin_of(name, st[name].to_numpy(dtype=float))
        cid = reg.concept(name, b)
        if ("dt__" + name) in st:
            dt = st["dt__" + name].to_numpy(dtype=float)
        elif name.startswith("hist_"):
            dt = np.full(N, HIST_DT)
        else:
            dt = np.zeros(N)
        cids.append(cid)
        fids.append(np.where(cid > 0, fi, -1))
        dts.append(np.nan_to_num(np.clip(dt, 0, None), nan=0.0))
    cids, fids, dts = np.stack(cids, 1), np.stack(fids, 1), np.stack(dts, 1)
    order = np.argsort(cids == 0, axis=1, kind="stable")
    cids, fids, dts = (np.take_along_axis(a, order, 1) for a in (cids, fids, dts))
    L = int(max(1, (cids > 0).sum(1).max()))
    if L > max_tokens:
        log.warning("evidence tokens truncated from %d to %d", L, max_tokens)
        L = max_tokens
    tab = np.full((N, len(reg.features)), np.nan, np.float32)
    for fi, f in enumerate(reg.features):
        if f["name"] in st:
            tab[:, fi] = st[f["name"]].to_numpy(dtype=float)
    return dict(cid=cids[:, :L].astype(np.int64), fid=fids[:, :L].astype(np.int64),
                dt=dts[:, :L].astype(np.float32), tab=tab)
