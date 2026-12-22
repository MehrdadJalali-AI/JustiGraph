"""Evaluation of explanation sets: per-visit rows (E1), temporal consistency (E2) and bootstrap tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from justigraph.common import Timer
from justigraph.explain import STATUS
from justigraph.stats import boot_rows

REF = "jps_t"


def jacc(a, b):
    u = a | b
    return len(a & b) / len(u) if u else 1.0


def explain_set(ex, data, idx, methods, H, cfg, rng, log, tag, ref_size=None):
    """Runs every method on every horizon for the visits idx. Returns per-visit rows and explanation sets.
    ref_size: dict (h, stay) -> size of the JPS-T set; each ranking is also evaluated cut at that size. Filled here
    when JPS-T is the first method, or taken from an earlier run."""
    e = cfg["explain"]
    bs = cfg["compute"]["explain_batch"]
    rows, sets = [], {}
    frac = np.asarray(e["frac_grid"])
    ref_size = {} if ref_size is None else ref_size
    for method in methods:
        with Timer(log, f"[{tag}] {method}"):
            for s0 in range(0, len(idx), bs):
                ib = idx[s0:s0 + bs]
                prev_sets = None
                for hi, h in enumerate(H):
                    c, d, z = data.batch_trim(hi, ib)
                    L = c.shape[1]
                    fid = data.fid[hi][ib][:, :L]
                    cn = c.cpu().numpy()
                    prev = None
                    if method == "jps_t" and prev_sets is not None:
                        pm = np.array([[cn[i, j] > 0 and (int(fid[i, j]), int(cn[i, j])) in prev_sets[i]
                                        for j in range(L)] for i in range(len(ib))], dtype=bool)
                        prev = torch.as_tensor(pm, device=c.device)
                    r = ex.run(method, c, d, z, rng, prev)
                    full_t = r["full"].unsqueeze(1)
                    S, valid = r["S"].cpu().numpy(), r["valid"].cpu().numpy()
                    ins = (r["ins"] - full_t).abs().cpu().numpy()
                    dele = (r["dele"] - full_t).abs().cpu().numpy()
                    base = r["empty"].unsqueeze(1) - full_t                      # path from f(V) to f(empty)
                    # deletion measured along that path and capped at its end: overshooting earns nothing
                    prog = torch.minimum(((r["dele"] - full_t) * base.sign()).clamp(min=0), base.abs()).cpu().numpy()
                    comp = (r["comp"] - r["full"]).abs().cpu().numpy()
                    suff = (r["suff"] - r["full"]).abs().cpu().numpy()
                    full, scores = r["full"].cpu().numpy(), r["scores"].cpu().numpy()
                    rate, half = r["rate"].cpu().numpy(), r["rate_half"].cpu().numpy()
                    size = S.sum(1)
                    status = ex.status(r["passed"].cpu().numpy(), suff, comp, size)
                    if method == REF:
                        ref_size.update({(h, int(st)): int(n) for st, n in zip(ib, size)})
                    mt = None
                    if method != REF and all((h, int(st)) in ref_size for st in ib):
                        rank = r["scores"].argsort(1, descending=True).argsort(1)
                        k = torch.as_tensor([ref_size[(h, int(st))] for st in ib], device=c.device).unsqueeze(1)
                        St = (rank < k) & r["valid"]
                        q = ex.evaluate(c, d, z, r["valid"], St, r["scores"], r["full"])
                        mt = (q["rate"].cpu().numpy(), (q["comp"] - q["full"]).abs().cpu().numpy(),
                              (q["suff"] - q["full"]).abs().cpu().numpy())
                    cur_sets = []
                    for i in range(len(ib)):
                        n = int(valid[i].sum())
                        sset = {(int(fid[i, j]), int(cn[i, j])) for j in np.where(S[i])[0]}
                        cur_sets.append(sset)
                        kq = np.clip(np.rint(frac * n).astype(int), 0, ins.shape[1] - 1)
                        row = {"stay": int(ib[i]), "method": method, "horizon": h, "n_evidence": n,
                               "size": int(size[i]), "size_frac": size[i] / max(n, 1),
                               **{st: float(status[i] == j) for j, st in enumerate(STATUS)},
                               "robust_rate": float(rate[i]), "robust_rate_half": float(half[i]),
                               "suff_gap": float(suff[i]), "comp_gap": float(comp[i]),
                               "necessary": float(comp[i] >= e["delta_logit"]),
                               "empty_gap": float(abs(base[i, 0].item())),
                               "auc_ins": float(ins[i, kq].mean()), "auc_del": float(dele[i, kq].mean()),
                               "auc_del_path": float(prog[i, kq].mean()),
                               "prob": float(1 / (1 + np.exp(-full[i]))), "y": float(data.y[ib[i]].item()),
                               "sec": r["sec"]}
                        if mt is not None:
                            row.update(m_robust_rate=float(mt[0][i]), m_comp_gap=float(mt[1][i]),
                                       m_suff_gap=float(mt[2][i]))
                        elif method == REF:
                            row.update(m_robust_rate=row["robust_rate"], m_comp_gap=row["comp_gap"],
                                       m_suff_gap=row["suff_gap"])
                        for k in e["k_grid"]:
                            kk = min(k, n)
                            row[f"ins_k{k}"] = float(ins[i, kk])
                            row[f"del_k{k}"] = float(dele[i, kk])
                        for q_, kqq in zip(frac, kq):
                            row[f"insf_{q_:.1f}"] = float(ins[i, kqq])
                            row[f"delf_{q_:.1f}"] = float(dele[i, kqq])
                            row[f"delp_{q_:.1f}"] = float(prog[i, kqq])
                        rows.append(row)
                        order = np.argsort(-np.where(valid[i], scores[i], -np.inf))[:n]
                        sets[(method, h, int(ib[i]))] = {"S": sset, "status": STATUS[int(status[i])],
                                                         "rank_fid": [int(fid[i, j]) for j in order],
                                                         "rank_cid": [int(cn[i, j]) for j in order],
                                                         "prob": float(1 / (1 + np.exp(-full[i])))}
                    prev_sets = cur_sets
    return pd.DataFrame(rows), sets


def certified_rate(k, n, min_cell):
    """Certified rate, blanked if it rests on 1..min_cell-1 visits on either side."""
    note = f"<{min_cell} certified" if 1 <= k < min_cell else (f"<{min_cell} not certified" if 1 <= n - k < min_cell else "")
    return {"certified_rate": np.nan if note else k / n, "certified_note": note}


def by_metric(df, metrics, by, group_col, cfg):
    """Long table: bootstrap rows per value of `by` and metric (columns of the pivot = methods)."""
    out = []
    for key, g in df.groupby(by):
        grp = g.drop_duplicates("stay").set_index("stay")[group_col]
        for m in metrics:
            piv = g.pivot(index="stay", columns="method", values=m)
            for r in boot_rows(piv, grp.loc[piv.index].to_numpy(), cfg, REF, "method"):
                out.append({by: key, "metric": m, **r})
    return pd.DataFrame(out)


def protect_status(t, k):
    """The four status rates of a method add up to 1. If exactly one of them is suppressed, the next smallest is
    blanked too; otherwise the hidden count would follow by subtraction."""
    t = t.copy()
    for _, g in t[t["metric"].isin(STATUS)].groupby(["horizon", "method"]):
        ones = g["n_events"].fillna(np.inf)                       # nan: almost all visits
        small = (ones >= 1) & (ones < k)
        rest = ones[(ones >= k) & np.isfinite(ones)]
        if small.sum() == 1 and len(rest):
            cols = ["mean", "lo", "hi", "n_events", "n_non_events", "ref_minus_method", "diff_lo", "diff_hi"]
            t.loc[rest.idxmin(), cols] = np.nan
    return t


E1_METRICS = ["size", "size_frac", *STATUS, "robust_rate", "robust_rate_half", "necessary", "suff_gap", "comp_gap",
              "auc_ins", "auc_del", "auc_del_path", "sec"]
E2_METRICS = ["jaccard", "drift", "drift_unchanged", "drift_changed", "any_drift_unchanged"]


def temporal_rows(sets, methods, idx, data, H, subj):
    """Set changes between consecutive decision times, per visit and method."""
    tokens = {}
    for hi, h in enumerate(H):
        cid = data.cid[hi][torch.as_tensor(idx, device=data.dev)].cpu().numpy()
        for i, st in enumerate(idx):
            tokens[(h, int(st))] = {int(f): int(c) for f, c in zip(data.fid[hi][st], cid[i]) if c > 0}
    out = []
    for method in methods:
        for a, b in zip(H[:-1], H[1:]):
            for st in idx:
                Sa = {f for f, _ in sets[(method, a, int(st))]["S"]}
                Sb = {f for f, _ in sets[(method, b, int(st))]["S"]}
                ta, tb = tokens[(a, int(st))], tokens[(b, int(st))]
                sym = Sa ^ Sb
                same = {f for f in sym if f in ta and f in tb and ta[f] == tb[f]}
                u = max(len(Sa | Sb), 1)
                out.append({"method": method, "pair": f"{a}->{b}", "stay": int(st), "subject": int(subj[st]),
                            "jaccard": jacc(Sa, Sb), "drift": len(sym) / u, "drift_unchanged": len(same) / u,
                            "drift_changed": (len(sym) - len(same)) / u, "any_drift_unchanged": float(len(same) > 0)})
    return pd.DataFrame(out)


def curve_table(rows, frac_grid):
    out = []
    for (h, m), g in rows.groupby(["horizon", "method"]):
        for q in frac_grid:
            a, b, p = g[f"insf_{q:.1f}"], g[f"delf_{q:.1f}"], g[f"delp_{q:.1f}"]
            se = np.sqrt(len(g))
            out.append({"horizon": h, "method": m, "frac": q, "n": len(g), "ins_gap_mean": a.mean(),
                        "ins_gap_se": a.std() / se, "del_gap_mean": b.mean(), "del_gap_se": b.std() / se,
                        "del_path_mean": p.mean(), "del_path_se": p.std() / se,
                        "empty_gap_mean": g["empty_gap"].mean()})
    return pd.DataFrame(out)


def direct_table(rows, trows, pairs, cfg):
    """Paired differences a - b with patient-level bootstrap CIs for chosen pairs of methods.
    Only means of continuous quantities and the share of visits with a smaller / equal / larger set."""
    from justigraph.stats import cluster_boot
    e, k = cfg["explain"], cfg["min_cell"]
    out = []

    def add(df, by, metrics):
        for key, g in df.groupby(by):
            grp = g.drop_duplicates("stay").set_index("stay")["subject"]
            for a, b in pairs:
                if not {a, b} <= set(g["method"]):
                    continue
                for m in metrics:
                    piv = g[g["method"].isin([a, b])].pivot(index="stay", columns="method", values=m)
                    v = {"diff": (piv[a] - piv[b]).to_numpy(float)}
                    if m == "size":
                        v.update(share_smaller=(v["diff"] < 0).astype(float), share_equal=(v["diff"] == 0).astype(float),
                                 share_larger=(v["diff"] > 0).astype(float))
                    hidden = any(1 <= x[np.isfinite(x)].sum() < k for n, x in v.items() if n != "diff")
                    est, _ = cluster_boot(v, grp.loc[piv.index].to_numpy(), e["bootstrap_n"], e["bootstrap_seed"])
                    for n, (mu, lo, hi) in est.items():
                        if n != "diff" and hidden:
                            mu = lo = hi = np.nan
                        out.append({"at": key, "metric": m, "method_a": a, "method_b": b, "quantity": n, "mean": mu,
                                    "lo": lo, "hi": hi, "mean_a": piv[a].mean() if n == "diff" else np.nan,
                                    "mean_b": piv[b].mean() if n == "diff" else np.nan, "n": len(piv)})

    add(rows, "horizon", ["size", "size_frac", "robust_rate", "suff_gap", "comp_gap", "auc_ins", "auc_del_path"])
    if trows is not None:
        add(trows, "pair", ["jaccard", "drift", "drift_unchanged"])
    return pd.DataFrame(out)
