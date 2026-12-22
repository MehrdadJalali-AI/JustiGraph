#!/usr/bin/env python
"""Step 04: explanations and their evaluation (all on the GPU).

E1 fidelity: size of the certified explanation (|S| and |S|/n), sufficiency/necessity rates, insertion and
   deletion curves (AUC), logit gaps at k = 1, 3, 5, 10, runtime; patient-level bootstrap CIs and paired
   differences vs JPS-T.
E2 temporal consistency across T0 -> T1 -> T3: Jaccard, drift, and drift on UNCHANGED evidence (explanation
   changes on evidence items whose value did not change between the horizons).
E3 stability: model-seed stability (seed 2 vs seed 1) and perturbation stability (one irrelevant evidence node
   removed) on a subset.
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

from justigraph.common import Paths, Timer, config_from_args, device, parser, read_json, setup_logging  # noqa: E402
from justigraph.explain import Explainer  # noqa: E402
from justigraph.registry import Registry  # noqa: E402
from justigraph.stats import cluster_boot  # noqa: E402
from justigraph.train import Data, load  # noqa: E402

REF = "jps_t"


def jacc(a, b):
    u = a | b
    return len(a & b) / len(u) if u else 1.0


def explain_set(ex, data, idx, methods, H, cfg, rng, log, tag, perturb=None):
    """Runs every method on every horizon for the visits idx. Returns per-visit rows and explanation sets.
    perturb: dict (method, h) -> array of token positions to remove (-1 = none)."""
    e = cfg["explain"]
    bs = cfg["compute"]["explain_batch"]
    rows, sets = [], {}
    frac = np.asarray(e["frac_grid"])
    for method in methods:
        with Timer(log, f"[{tag}] {method}"):
            for s0 in range(0, len(idx), bs):
                ib = idx[s0:s0 + bs]
                prev_sets = None
                for hi, h in enumerate(H):
                    c, d, z = data.batch(hi, ib)
                    fid = data.fid[hi][ib]
                    if perturb is not None:
                        pos = perturb[(method, h)][s0:s0 + bs]
                        c = c.clone()
                        sel = np.where(pos >= 0)[0]
                        c[torch.as_tensor(sel, device=c.device), torch.as_tensor(pos[sel], device=c.device)] = 0
                    cn = c.cpu().numpy()
                    prev = None
                    if method == "jps_t" and prev_sets is not None:
                        pm = np.zeros(cn.shape, np.float32)
                        for i in range(len(ib)):
                            for j in range(cn.shape[1]):
                                if cn[i, j] > 0 and (int(fid[i, j]), int(cn[i, j])) in prev_sets[i]:
                                    pm[i, j] = 1.0
                        prev = torch.as_tensor(pm, device=c.device)
                    r = ex.run(method, c, d, z, rng, prev)
                    S = r["S"].cpu().numpy()
                    valid = r["valid"].cpu().numpy()
                    full = r["full"].float().cpu().numpy()
                    ins = (r["ins"] - r["full"].unsqueeze(1)).abs().float().cpu().numpy()
                    dele = (r["dele"] - r["full"].unsqueeze(1)).abs().float().cpu().numpy()
                    comp = (r["comp"] - r["full"]).abs().float().cpu().numpy()
                    suff = (r["suff"] - r["full"]).abs().float().cpu().numpy()
                    scores = r["scores"].float().cpu().numpy()
                    cur_sets = []
                    for i in range(len(ib)):
                        n = int(valid[i].sum())
                        sset = {(int(fid[i, j]), int(cn[i, j])) for j in np.where(S[i])[0]}
                        cur_sets.append(sset)
                        kq = np.clip(np.rint(frac * n).astype(int), 0, ins.shape[1] - 1)
                        row = {"stay": int(ib[i]), "method": method, "horizon": h, "n_evidence": n,
                               "size": int(S[i].sum()), "size_frac": S[i].sum() / max(n, 1),
                               "empty": float(S[i].sum() == 0),
                               "suff_gap": float(suff[i]), "comp_gap": float(comp[i]),
                               "sufficient": float(suff[i] <= e["epsilon_logit"] + 1e-6),
                               "necessary": float(comp[i] >= e["delta_logit"]),
                               "auc_ins": float(ins[i, kq].mean()), "auc_del": float(dele[i, kq].mean()),
                               "prob": float(1 / (1 + np.exp(-full[i]))), "y": float(data.y[ib[i]].item()),
                               "sec": r["sec"]}
                        for k in e["k_grid"]:
                            kk = min(k, n)
                            row[f"ins_k{k}"] = float(ins[i, kk])
                            row[f"del_k{k}"] = float(dele[i, kk])
                        for q, kqq in zip(frac, kq):
                            row[f"insf_{q:.1f}"] = float(ins[i, kqq])
                            row[f"delf_{q:.1f}"] = float(dele[i, kqq])
                        rows.append(row)
                        order = np.argsort(-np.where(valid[i], scores[i], -np.inf))[:n]
                        sets[(method, h, int(ib[i]))] = {"S": sset, "rank_fid": [int(fid[i, j]) for j in order],
                                                         "rank_cid": [int(cn[i, j]) for j in order],
                                                         "prob": float(1 / (1 + np.exp(-full[i])))}
                    prev_sets = cur_sets
    return pd.DataFrame(rows), sets


def boot_table(df, metrics, keys, groups_col, cfg, ref=REF):
    e = cfg["explain"]
    out = []
    for h, gh in df.groupby("horizon"):
        piv = {m: gh.pivot(index="stay", columns="method", values=m) for m in metrics}
        stays = piv[metrics[0]].index.to_numpy()
        grp = gh.drop_duplicates("stay").set_index("stay").loc[stays, groups_col].to_numpy()
        for m in metrics:
            vals = {meth: piv[m][meth].to_numpy(dtype=float) for meth in piv[m].columns}
            est, diff = cluster_boot(vals, grp, e["bootstrap_n"], e["bootstrap_seed"], ref=ref if ref in vals else None)
            for meth, (mu, lo, hi) in est.items():
                d = diff.get(meth, (np.nan,) * 3)
                out.append({"horizon": h, "metric": m, "method": meth, "mean": mu, "lo": lo, "hi": hi,
                            "n": int(np.isfinite(vals[meth]).sum()), "ref_minus_method": d[0],
                            "diff_lo": d[1], "diff_hi": d[2]})
    return pd.DataFrame(out)


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("04_explain", cfg, paths)
    dev = device(cfg)
    log.info("device=%s", dev)
    reg = Registry.from_json(read_json(paths.processed / "registry.json"))
    with np.load(paths.processed / "encoded.npz", allow_pickle=False) as z:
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

    m0 = load(paths.checkpoints / f"graph_main_s{seeds[0]}.pt", reg, cfg, len(H), dev)
    ex0 = Explainer(m0, data, cfg, dev)
    rows, sets = explain_set(ex0, data, idx, methods, H, cfg, rng, log, "main")
    rows["subject"] = subj[rows["stay"].to_numpy()]
    rows.to_parquet(paths.processed / "explain_rows.parquet", index=False)
    with open(paths.processed / "explanations.pkl", "wb") as fh:
        pickle.dump(sets, fh)

    tab = paths.results / "tables"
    fig = paths.results / "figdata"
    tab.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    mets = ["size", "size_frac", "empty", "auc_ins", "auc_del", "sufficient", "necessary", "suff_gap", "comp_gap", "sec"]
    boot_table(rows, mets, ["horizon"], "subject", cfg).to_csv(tab / "E1_fidelity.csv", index=False)
    kcols = [c for c in rows if c.startswith("ins_k") or c.startswith("del_k")]
    rows.groupby(["horizon", "method"])[kcols].mean().reset_index().to_csv(tab / "E1_at_k.csv", index=False)
    cur = []
    for (h, m), g in rows.groupby(["horizon", "method"]):
        for q in e["frac_grid"]:
            a, b = g[f"insf_{q:.1f}"], g[f"delf_{q:.1f}"]
            cur.append({"horizon": h, "method": m, "frac": q, "n": len(g), "ins_gap_mean": a.mean(),
                        "ins_gap_se": a.std() / np.sqrt(len(g)), "del_gap_mean": b.mean(),
                        "del_gap_se": b.std() / np.sqrt(len(g))})
    pd.DataFrame(cur).to_csv(fig / "curves.csv", index=False)
    dist = rows.groupby(["horizon", "method"]).agg(
        n=("size", "size"), size_mean=("size", "mean"), size_median=("size", "median"),
        size_q10=("size", lambda s: s.quantile(.1)), size_q25=("size", lambda s: s.quantile(.25)),
        size_q75=("size", lambda s: s.quantile(.75)), size_q90=("size", lambda s: s.quantile(.9)),
        frac_mean=("size_frac", "mean"), evidence_mean=("n_evidence", "mean")).reset_index()
    dist.to_csv(fig / "size_distribution.csv", index=False)
    by_y = rows.groupby(["horizon", "method", "y"])[["size", "auc_ins", "auc_del", "necessary"]].mean().reset_index()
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
    out = []
    for pair, g in tr.groupby("pair"):
        for m in ["jaccard", "drift", "drift_unchanged", "drift_changed", "any_drift_unchanged"]:
            piv = g.pivot(index="stay", columns="method", values=m)
            grp = g.drop_duplicates("stay").set_index("stay").loc[piv.index, "subject"].to_numpy()
            est, diff = cluster_boot({k: piv[k].to_numpy(dtype=float) for k in piv}, grp, e["bootstrap_n"],
                                     e["bootstrap_seed"], ref=REF)
            for meth, (mu, lo, hi) in est.items():
                dd = diff.get(meth, (np.nan,) * 3)
                out.append({"pair": pair, "metric": m, "method": meth, "mean": mu, "lo": lo, "hi": hi,
                            "n": len(piv), "ref_minus_method": dd[0], "diff_lo": dd[1], "diff_hi": dd[2]})
    pd.DataFrame(out).to_csv(tab / "E2_temporal.csv", index=False)

    # ---------------------------------------------------------------- E3 stability
    sub = np.sort(rng.choice(idx, min(e["stability_stays"], len(idx)), replace=False))
    srows = []
    if len(seeds) > 1:
        m1 = load(paths.checkpoints / f"graph_main_s{seeds[1]}.pt", reg, cfg, len(H), dev)
        _, sets1 = explain_set(Explainer(m1, data, cfg, dev), data, sub, methods, H, cfg, rng, log, "seed2")
        for (method, h, st), v in sets1.items():
            srows.append({"kind": "model_seed", "method": method, "horizon": h, "stay": st, "subject": int(subj[st]),
                          "jaccard": jacc({f for f, _ in v["S"]}, {f for f, _ in sets[(method, h, st)]["S"]})})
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
    out = []
    for (kind, h), g in sr.groupby(["kind", "horizon"]):
        piv = g.pivot(index="stay", columns="method", values="jaccard")
        grp = g.drop_duplicates("stay").set_index("stay").loc[piv.index, "subject"].to_numpy()
        est, diff = cluster_boot({k: piv[k].to_numpy(dtype=float) for k in piv}, grp, e["bootstrap_n"],
                                 e["bootstrap_seed"], ref=REF)
        for meth, (mu, lo, hi) in est.items():
            dd = diff.get(meth, (np.nan,) * 3)
            out.append({"kind": kind, "horizon": h, "method": meth, "jaccard": mu, "lo": lo, "hi": hi, "n": len(piv),
                        "ref_minus_method": dd[0], "diff_lo": dd[1], "diff_hi": dd[2]})
    pd.DataFrame(out).to_csv(tab / "E3_stability.csv", index=False)

    # ---------------------------------------------------------------- E4 removal-aware training ablation
    abl = paths.checkpoints / f"graph_no_removal_training_s{seeds[0]}.pt"
    if abl.exists():
        mm = [m for m in ["jps_t", "shapley", "occlusion", "ig"] if m in methods]
        ma = load(abl, reg, cfg, len(H), dev)
        ra, _ = explain_set(Explainer(ma, data, cfg, dev), data, sub, mm, H, cfg, rng, log, "no_removal")
        rm = rows[rows["stay"].isin(sub) & rows["method"].isin(mm)]
        both = pd.concat([rm.assign(model="removal_aware"), ra.assign(model="no_removal_training")])
        g = both.groupby(["model", "method", "horizon"]).agg(
            n=("size", "size"), size=("size", "mean"), size_frac=("size_frac", "mean"), auc_ins=("auc_ins", "mean"),
            auc_del=("auc_del", "mean"), necessary=("necessary", "mean")).reset_index()
        g.to_csv(tab / "E4_removal_training.csv", index=False)
    log.info("E1 summary:\n%s", rows.groupby(["horizon", "method"])[["size", "auc_ins", "auc_del", "necessary"]]
             .mean().round(3).to_string())


if __name__ == "__main__":
    main()
