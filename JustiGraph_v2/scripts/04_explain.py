#!/usr/bin/env python
"""Step 04: robust certified explanations and their evaluation (all on the GPU). The evidence graphs and the
models are those of version 1 (read-only); nothing is trained here.

E1 fidelity: status of the sets (certified / sufficient_only / baseline / uncertified), size, pass rates over
   random contexts (the certificate's distribution and a fixed keep rate of 0.5), necessity, insertion and
   deletion curves, runtime; patient-level bootstrap CIs and paired differences vs JPS-T.
E1 matched size: every ranking cut at the size of the JPS-T set of the same visit.
Calibration (first): epsilon and robust_p are chosen on the unused "select" split by a rule fixed in the config;
   the table also shows how size depends on them.
E2 temporal consistency across T0 -> T1 -> T3: Jaccard, drift, and drift on UNCHANGED evidence.
E3 stability: other model seeds, repeated search with new random contexts, one irrelevant node removed.
E4 removal-aware training ablation: the same explainers on the model trained without evidence removal.
Outputs: results/<tag>/tables/E*.csv, results/<tag>/figdata/*.csv (aggregates); per-visit rows and the
explanation sets stay in outputs/processed (server only)."""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from justigraph.common import Paths, Timer, config_from_args, device, parser, read_json, setup_logging, write_json  # noqa: E402
from justigraph.explain import STATUS, Explainer  # noqa: E402
from justigraph.registry import Registry  # noqa: E402
from justigraph.stats import boot_rows  # noqa: E402
from justigraph.train import Data, load  # noqa: E402

REF = "jps_t"


def jacc(a, b):
    u = a | b
    return len(a & b) / len(u) if u else 1.0


def explain_set(ex, data, idx, methods, H, cfg, rng, log, tag, perturb=None, matched=False):
    """Runs every method on every horizon for the visits idx. Returns per-visit rows and explanation sets.
    perturb: dict (method, h) -> array of token positions to remove (-1 = none).
    matched: also evaluates each ranking cut at the size of the JPS-T set (JPS-T must come first in methods)."""
    e = cfg["explain"]
    bs = cfg["compute"]["explain_batch"]
    rows, sets = [], {}
    frac = np.asarray(e["frac_grid"])
    ref_size = {}
    for method in methods:
        with Timer(log, f"[{tag}] {method}"):
            for s0 in range(0, len(idx), bs):
                ib = idx[s0:s0 + bs]
                prev_sets = None
                for hi, h in enumerate(H):
                    c, d, z = data.batch_trim(hi, ib)
                    L = c.shape[1]
                    fid = data.fid[hi][ib][:, :L]
                    if perturb is not None:
                        pos = perturb[(method, h)][s0:s0 + bs]
                        c = c.clone()
                        sel = np.where(pos >= 0)[0]
                        c[torch.as_tensor(sel, device=c.device), torch.as_tensor(pos[sel], device=c.device)] = 0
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
                    if matched and method == REF:
                        ref_size[(h, s0)] = size
                    mt = None
                    if matched and method != REF and (h, s0) in ref_size:
                        rank = r["scores"].argsort(1, descending=True).argsort(1)
                        k = torch.as_tensor(ref_size[(h, s0)], device=c.device).unsqueeze(1)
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
                        elif matched and method == REF:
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


def calibrate(ex, data, arrays, H, cfg, rng, log):
    """Chooses epsilon_logit and robust_p on a split that neither training nor the evaluation uses.
    Rule (fixed in the config before the run): the strictest pair of the grid whose median set size, over all
    horizons, is at most max_median_size for every calibration method; the last pair if none qualifies."""
    k = cfg["explain"]["calibration"]
    pool = np.where(arrays["split"] == k["split"])[0]
    y = arrays["y"]
    half = k["n_stays"] // 2
    idx = np.sort(np.concatenate([rng.choice(g, min(len(g), half), replace=False)
                                  for g in (pool[y[pool] == 1], pool[y[pool] == 0])]))
    out, chosen = [], None
    for eps, p in k["grid"]:
        ex.set_certificate(eps, p)
        r, _ = explain_set(ex, data, idx, k["methods"], H, cfg, rng, log, f"calibration eps={eps} p={p}")
        med = r.groupby("method")["size"].median()
        if chosen is None and (med <= k["max_median_size"]).all():
            chosen = (eps, p)
        for (h, m), g in r.groupby(["horizon", "method"]):
            out.append({"epsilon_logit": eps, "robust_p": p, "horizon": h, "method": m, "n": len(g),
                        "size_mean": g["size"].mean(), "size_median": g["size"].median(),
                        "size_frac": g["size_frac"].mean(), "robust_rate": g["robust_rate"].mean(),
                        **certified_rate(int(g["certified"].sum()), len(g), cfg["min_cell"])})
    rule_met = chosen is not None
    chosen = chosen or tuple(k["grid"][-1])
    t = pd.DataFrame(out)
    t["chosen"] = (t["epsilon_logit"] == chosen[0]) & (t["robust_p"] == chosen[1])
    log.info("certificate chosen on split %s: epsilon=%.2f robust_p=%.2f (size limit met: %s)", k["split"], *chosen,
             rule_met)
    return chosen, rule_met, t


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("04_explain", cfg, paths)
    dev = device(cfg)
    log.info("device=%s", dev)
    reg = Registry.from_json(read_json(paths.src_processed / "registry.json"))
    with np.load(paths.src_processed / "encoded.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    H = cfg["horizons"]
    data = Data(arrays, H, dev)
    e = cfg["explain"]
    seeds = cfg["project"]["seeds"]
    methods = e["methods"]
    rng = np.random.default_rng(e["bootstrap_seed"])
    subj = arrays["subject_id"]

    pool = np.where(arrays["split"] == e["split"])[0]
    y = arrays["y"]
    pos, neg = pool[y[pool] == 1], pool[y[pool] == 0]
    npos = min(len(pos), e["n_stays"] // 2)
    idx = np.sort(np.concatenate([rng.choice(pos, npos, replace=False),
                                  rng.choice(neg, min(len(neg), e["n_stays"] - npos), replace=False)]))
    log.info("explaining %d visits (%d positive) at %s", len(idx), npos, H)

    m0 = load(paths.src_checkpoints / f"graph_main_s{seeds[0]}.pt", reg, cfg, len(H), dev)
    ex0 = Explainer(m0, data, cfg, dev)
    tab = paths.results / "tables"
    fig = paths.results / "figdata"
    tab.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    rule_met = None
    if e["calibration"]["enabled"]:
        # own random stream, so the test visits stay the same with and without calibration
        (eps, p), rule_met, t = calibrate(ex0, data, arrays, H, cfg, np.random.default_rng(e["bootstrap_seed"] + 1), log)
        t.to_csv(tab / "E1_calibration.csv", index=False)
        e["epsilon_logit"], e["robust_p"] = eps, p
    ex0.set_certificate(e["epsilon_logit"], e["robust_p"])
    write_json(paths.results / "certificate.json",
               {"epsilon_logit": e["epsilon_logit"], "robust_p": e["robust_p"], "delta_logit": e["delta_logit"],
                "audit_confidence": e["audit_confidence"], "calibrated": bool(e["calibration"]["enabled"]),
                "size_limit_met": rule_met})
    rows, sets = explain_set(ex0, data, idx, methods, H, cfg, rng, log, "main", matched=True)
    rows["subject"] = subj[rows["stay"].to_numpy()]
    rows.to_parquet(paths.processed / "explain_rows.parquet", index=False)
    with open(paths.processed / "explanations.pkl", "wb") as fh:
        pickle.dump(sets, fh)
    mets = ["size", "size_frac", *STATUS, "robust_rate", "robust_rate_half", "necessary", "suff_gap", "comp_gap",
            "auc_ins", "auc_del", "auc_del_path", "sec"]
    protect_status(by_metric(rows, mets, "horizon", "subject", cfg), cfg["min_cell"]).to_csv(tab / "E1_fidelity.csv", index=False)
    by_metric(rows, ["m_robust_rate", "m_suff_gap", "m_comp_gap"], "horizon", "subject", cfg).to_csv(
        tab / "E1_matched_size.csv", index=False)
    kcols = [c for c in rows if c.startswith("ins_k") or c.startswith("del_k")]
    rows.groupby(["horizon", "method"])[kcols].mean().reset_index().to_csv(tab / "E1_at_k.csv", index=False)
    cur = []
    for (h, m), g in rows.groupby(["horizon", "method"]):
        for q in e["frac_grid"]:
            a, b, p = g[f"insf_{q:.1f}"], g[f"delf_{q:.1f}"], g[f"delp_{q:.1f}"]
            cur.append({"horizon": h, "method": m, "frac": q, "n": len(g), "ins_gap_mean": a.mean(),
                        "ins_gap_se": a.std() / np.sqrt(len(g)), "del_gap_mean": b.mean(),
                        "del_gap_se": b.std() / np.sqrt(len(g)), "del_path_mean": p.mean(),
                        "del_path_se": p.std() / np.sqrt(len(g)), "empty_gap_mean": g["empty_gap"].mean()})
    pd.DataFrame(cur).to_csv(fig / "curves.csv", index=False)
    dist = rows.groupby(["horizon", "method"]).agg(
        n=("size", "size"), size_mean=("size", "mean"), size_median=("size", "median"),
        size_q10=("size", lambda s: s.quantile(.1)), size_q25=("size", lambda s: s.quantile(.25)),
        size_q75=("size", lambda s: s.quantile(.75)), size_q90=("size", lambda s: s.quantile(.9)),
        frac_mean=("size_frac", "mean"), evidence_mean=("n_evidence", "mean")).reset_index()
    dist.to_csv(fig / "size_distribution.csv", index=False)
    by_y = rows.groupby(["horizon", "method", "y"])[["size", "robust_rate", "comp_gap", "auc_ins", "auc_del_path"]].mean().reset_index()
    by_y["n"] = rows.groupby(["horizon", "method", "y"]).size().to_numpy()
    by_y.to_csv(tab / "E1_by_label.csv", index=False)

    # ---------------------------------------------------------------- E2 temporal consistency
    tokens = {}
    for hi, h in enumerate(H):
        cid = data.cid[hi][torch.as_tensor(idx, device=dev)].cpu().numpy()
        fid = data.fid[hi][idx]
        for i, st in enumerate(idx):
            tokens[(h, int(st))] = {int(f): int(c) for f, c in zip(fid[i], cid[i]) if c > 0}
    trows = []
    for method in methods:
        for a, b in zip(H[:-1], H[1:]):
            for st in idx:
                Sa = {f for f, _ in sets[(method, a, int(st))]["S"]}
                Sb = {f for f, _ in sets[(method, b, int(st))]["S"]}
                ta, tb = tokens[(a, int(st))], tokens[(b, int(st))]
                sym = Sa ^ Sb
                unj = {f for f in sym if f in ta and f in tb and ta[f] == tb[f]}
                u = max(len(Sa | Sb), 1)
                trows.append({"method": method, "pair": f"{a}->{b}", "stay": int(st), "subject": int(subj[st]),
                              "jaccard": jacc(Sa, Sb), "drift": len(sym) / u, "drift_unchanged": len(unj) / u,
                              "drift_changed": (len(sym) - len(unj)) / u, "any_drift_unchanged": float(len(unj) > 0)})
    tr = pd.DataFrame(trows)
    by_metric(tr, ["jaccard", "drift", "drift_unchanged", "drift_changed", "any_drift_unchanged"], "pair", "subject",
              cfg).to_csv(tab / "E2_temporal.csv", index=False)

    # ---------------------------------------------------------------- E3 stability
    sub = np.sort(rng.choice(idx, min(e["stability_stays"], len(idx)), replace=False))
    srows = []

    def compare(other, kind):
        for (method, h, st), v in other.items():
            srows.append({"kind": kind, "method": method, "horizon": h, "stay": st, "subject": int(subj[st]),
                          "jaccard": jacc({f for f, _ in v["S"]}, {f for f, _ in sets[(method, h, st)]["S"]})})

    for s in seeds[1:]:
        m1 = load(paths.src_checkpoints / f"graph_main_s{s}.pt", reg, cfg, len(H), dev)
        compare(explain_set(Explainer(m1, data, cfg, dev), data, sub, methods, H, cfg, rng, log, f"seed {s}")[1],
                "model_seed")
    compare(explain_set(ex0, data, sub, methods, H, cfg, rng, log, "resampling")[1], "resampling")
    pert, removed = {}, {}
    for method in methods:
        for hi, h in enumerate(H):
            pos = np.full(len(sub), -1)
            fid = data.fid[hi][sub]
            cid = data.cid[hi][torch.as_tensor(sub, device=dev)].cpu().numpy()
            for i, st in enumerate(sub):
                inS = {f for f, _ in sets[(method, h, int(st))]["S"]}
                cand = [j for j in range(cid.shape[1]) if cid[i, j] > 0 and int(fid[i, j]) not in inS]
                if cand:
                    pos[i] = rng.choice(cand)
                    removed[(method, h, int(st))] = int(fid[i, pos[i]])
            pert[(method, h)] = pos
    _, setsp = explain_set(ex0, data, sub, methods, H, cfg, rng, log, "perturb", perturb=pert)
    for (method, h, st), v in setsp.items():
        if (method, h, st) not in removed:
            continue
        a = {f for f, _ in v["S"]} - {removed[(method, h, st)]}
        b = {f for f, _ in sets[(method, h, st)]["S"]}
        srows.append({"kind": "perturbation", "method": method, "horizon": h, "stay": st, "subject": int(subj[st]),
                      "jaccard": jacc(a, b)})
    sr = pd.DataFrame(srows)
    sr = sr.groupby(["kind", "method", "horizon", "stay", "subject"], as_index=False)["jaccard"].mean()  # over seeds
    out = []
    for kind, g in sr.groupby("kind"):
        t = by_metric(g, ["jaccard"], "horizon", "subject", cfg).drop(columns="metric").rename(columns={"mean": "jaccard"})
        out.append(t.assign(kind=kind))
    pd.concat(out).to_csv(tab / "E3_stability.csv", index=False)

    # ---------------------------------------------------------------- E4 removal-aware training ablation
    abl = paths.src_checkpoints / f"graph_no_removal_training_s{seeds[0]}.pt"
    if abl.exists():
        mm = [m for m in ["jps_t", "shapley", "shapley_prune", "occlusion"] if m in methods]
        ma = load(abl, reg, cfg, len(H), dev)
        ra, _ = explain_set(Explainer(ma, data, cfg, dev), data, sub, mm, H, cfg, rng, log, "no_removal")
        rm = rows[rows["stay"].isin(sub) & rows["method"].isin(mm)]
        both = pd.concat([rm.assign(model="removal_aware"), ra.assign(model="no_removal_training")])
        g = both.groupby(["model", "method", "horizon"]).agg(
            n=("size", "size"), size=("size", "mean"), size_frac=("size_frac", "mean"), auc_ins=("auc_ins", "mean"),
            auc_del_path=("auc_del_path", "mean"), robust_rate=("robust_rate", "mean"),
            cert=("certified", "sum")).reset_index()
        rate = pd.DataFrame([certified_rate(int(a), int(b), cfg["min_cell"]) for a, b in zip(g.pop("cert"), g["n"])])
        g = pd.concat([g, rate], axis=1)
        g.to_csv(tab / "E4_removal_training.csv", index=False)
    log.info("E1 summary:\n%s", rows.groupby(["horizon", "method"])[["size", "certified", "robust_rate", "comp_gap"]]
             .mean().round(3).to_string())


if __name__ == "__main__":
    main()
