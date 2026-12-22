#!/usr/bin/env python
"""Step 04: Tree-of-Evidence baseline under the version-2 certificate, and direct paired comparisons.

Default: only the new methods are computed, on the version-2 visits; the rows of all other methods are read from
version 2. The tables E1_fidelity, E1_matched_size and E2_temporal then hold all methods, and E1_E2_direct holds the paired
differences between the pairs of explain.direct_pairs (among them JPS and Shapley + pruning).
--set project.run_tag=temporal (run_justigraph.sh --temporal): the methods of explain.temporal_methods are computed on
the temporal test set, which no earlier explanation run has used, with the same certificate."""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from justigraph import evaluation as E  # noqa: E402
from justigraph.common import Paths, config_from_args, device, parser, read_json, setup_logging  # noqa: E402
from justigraph.explain import Explainer  # noqa: E402
from justigraph.registry import Registry  # noqa: E402
from justigraph.train import Data, load  # noqa: E402


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("04_baseline", cfg, paths)
    dev = device(cfg)
    e, H, seeds = cfg["explain"], cfg["horizons"], cfg["project"]["seeds"]
    cert = read_json(paths.results / "certificate.json")
    e.update(epsilon_logit=cert["epsilon_logit"], robust_p=cert["robust_p"], delta_logit=cert["delta_logit"])
    log.info("device=%s | epsilon=%.2f robust_p=%.2f (from version 2)", dev, e["epsilon_logit"], e["robust_p"])
    reg = Registry.from_json(read_json(paths.src_processed / "registry.json"))
    with np.load(paths.src_processed / "encoded.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    data = Data(arrays, H, dev)
    subj, y = arrays["subject_id"], arrays["y"]
    ex = Explainer(load(paths.src_checkpoints / f"graph_main_s{seeds[0]}.pt", reg, cfg, len(H), dev), data, cfg, dev)
    rng = np.random.default_rng(e["bootstrap_seed"] + 21)

    if cfg["project"]["run_tag"] == "temporal":
        pool = np.where(arrays["split"] == "test_temporal")[0]
        pos, neg = pool[y[pool] == 1], pool[y[pool] == 0]
        npos = min(len(pos), e["n_stays"] // 2)
        idx = np.sort(np.concatenate([rng.choice(pos, npos, replace=False),
                                      rng.choice(neg, min(len(neg), e["n_stays"] - npos), replace=False)]))
        methods, old, sets, ref_size = e["temporal_methods"], None, {}, None
    else:
        old = pd.read_parquet(paths.v2_processed / "explain_rows.parquet")
        with open(paths.v2_processed / "explanations.pkl", "rb") as fh:
            sets = pickle.load(fh)
        idx = np.sort(old["stay"].unique())
        if len(idx) > e["n_stays"]:
            idx = np.sort(rng.choice(idx, e["n_stays"], replace=False))
            old = old[old["stay"].isin(idx)]
        methods = e["new_methods"]
        ref_size = {(h, st): len(v["S"]) for (m, h, st), v in sets.items() if m == E.REF}
    log.info("%d visits, computing %s", len(idx), methods)
    rows, new_sets = E.explain_set(ex, data, idx, methods, H, cfg, rng, log, "main", ref_size=ref_size)
    rows["subject"] = subj[rows["stay"].to_numpy()]
    rows.to_parquet(paths.processed / "explain_rows.parquet", index=False)
    with open(paths.processed / "explanations.pkl", "wb") as fh:
        pickle.dump(new_sets, fh)
    if old is not None:
        rows = pd.concat([old, rows], ignore_index=True)
        methods = list(dict.fromkeys(old["method"])) + methods
    sets = {**sets, **new_sets}

    tab, fig = paths.results / "tables", paths.results / "figdata"
    tab.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    k = cfg["min_cell"]
    E.protect_status(E.by_metric(rows, E.E1_METRICS, "horizon", "subject", cfg), k).to_csv(tab / "E1_fidelity.csv", index=False)
    E.by_metric(rows, ["m_robust_rate", "m_suff_gap", "m_comp_gap"], "horizon", "subject", cfg).to_csv(
        tab / "E1_matched_size.csv", index=False)
    E.curve_table(rows, e["frac_grid"]).to_csv(fig / "curves.csv", index=False)
    rows.groupby(["horizon", "method"]).agg(
        n=("size", "size"), size_mean=("size", "mean"), size_median=("size", "median"),
        size_q10=("size", lambda s: s.quantile(.1)), size_q25=("size", lambda s: s.quantile(.25)),
        size_q75=("size", lambda s: s.quantile(.75)), size_q90=("size", lambda s: s.quantile(.9)),
        frac_mean=("size_frac", "mean"), evidence_mean=("n_evidence", "mean")).reset_index().to_csv(
        fig / "size_distribution.csv", index=False)
    tr = E.temporal_rows(sets, methods, idx, data, H, subj)
    E.by_metric(tr, E.E2_METRICS, "pair", "subject", cfg).to_csv(tab / "E2_temporal.csv", index=False)
    # T0 follows the index ECG and T1 the arrival, so T0 can be LATER than T1: E2 again without those visits
    stays = pd.read_parquet(paths.src_processed / "stays.parquet").set_index("stay_id").loc[arrays["stay_id"][idx]]
    late = (stays["T0"] > stays["T1"]).to_numpy()
    cnt = [{"visits": g, "n": int(m.sum()), "n_t0_after_t1": int((late & m).sum()), "n_t0_not_after_t1": int((~late & m).sum())}
           for g, m in (("all", np.ones(len(idx), bool)), ("ACS", y[idx] == 1), ("no ACS", y[idx] == 0))]
    small = any(1 <= v < k for r in cnt for v in (r["n_t0_after_t1"], r["n_t0_not_after_t1"]))
    if small:                                                    # a small group could be found by subtraction
        cnt = cnt[:1] if all(not 1 <= v < k for v in (cnt[0]["n_t0_after_t1"], cnt[0]["n_t0_not_after_t1"])) else []
    if cnt:
        pd.DataFrame(cnt).to_csv(tab / "E2_time_order.csv", index=False)
    log.info("%d of %d explained visits have T0 later than T1", late.sum(), len(idx))
    both = tr["pair"] == "T0->T1"
    order = tr[both & ~tr["stay"].isin(idx[late])].assign(pair="T0->T1, T0<=T1")
    if len(order):
        t = E.by_metric(order, E.E2_METRICS, "pair", "subject", cfg)
        if 1 <= late.sum() < k:
            t["n"] = np.nan
        t.to_csv(tab / "E2_temporal_ordered.csv", index=False)
    d = E.direct_table(rows, pd.concat([tr, order]), e["direct_pairs"], cfg)
    if 1 <= late.sum() < k:
        d.loc[d["at"] == "T0->T1, T0<=T1", "n"] = np.nan
    d.to_csv(tab / "E1_E2_direct.csv", index=False)
    log.info("sizes and sets:\n%s", rows.groupby(["horizon", "method"])[["size", "certified", "robust_rate", "comp_gap"]]
             .mean().round(3).to_string())
    log.info("size, method_a - method_b:\n%s", d[(d.metric == "size") & (d.quantity == "diff")][
        ["at", "method_a", "method_b", "mean", "lo", "hi"]].round(3).to_string())


if __name__ == "__main__":
    main()
