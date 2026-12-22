#!/usr/bin/env python
"""Step 05 (E5): verifiable LLM narratives with a LOCAL open-weights model (vLLM on the GPU, 127.0.0.1).

For each sampled visit and horizon the LLM explains the fixed model estimate under three conditions:
  certified     evidence = the certified JPS-T set (sufficient by construction), citations required
  shapley_topk  evidence = the same number of top-ranked Shapley evidence nodes, citations required
  free          all evidence at that time, citations optional
Deterministic checks (justigraph/narrative.py) and NARRATIVE SUFFICIENCY: the evidence the narrative refers to
is fed back to the prediction model; it is sufficient if it reproduces the model output (|logit gap| <= epsilon).
Narratives stay on the server (outputs/processed); only aggregate rates are exported.
"""
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from justigraph import narrative as N  # noqa: E402
from justigraph.common import Paths, Timer, config_from_args, device, parser, read_json, setup_logging  # noqa: E402
from justigraph.explain import Explainer  # noqa: E402
from justigraph.llm import LocalLLM, VLLMServer  # noqa: E402
from justigraph.registry import Registry  # noqa: E402
from justigraph.stats import cluster_boot  # noqa: E402
from justigraph.train import Data, load  # noqa: E402

METRICS = ["parse_ok", "uncited_claims", "invalid_citation", "unsupported_mention", "absent_finding",
           "direction_error", "risk_category_error", "narrative_sufficient", "coverage_of_certified"]


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("05_narratives", cfg, paths)
    C = cfg["llm"]
    if not C["enabled"]:
        log.info("llm.enabled=false -> skipped")
        return
    dev = device(cfg)
    reg = Registry.from_json(read_json(paths.processed / "registry.json"))
    with np.load(paths.processed / "encoded.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    H = cfg["horizons"]
    data = Data(arrays, H, dev)
    seeds = cfg["project"]["seeds"]
    m0 = load(paths.checkpoints / f"graph_main_s{seeds[0]}.pt", reg, cfg, len(H), dev)
    ex = Explainer(m0, data, cfg, dev)
    with open(paths.processed / "explanations.pkl", "rb") as fh:
        sets = pickle.load(fh)
    llm = LocalLLM(cfg)
    server = VLLMServer(cfg, log, paths.logs)
    with server as proc:
        if not llm.alive():
            if proc is None:
                log.warning("no local LLM server -> step 05 skipped (results without E5)")
                return
            t0 = time.time()
            while not llm.alive():
                if proc.poll() is not None or time.time() - t0 > C["startup_wait_s"]:
                    log.error("vLLM did not start (see logs/vllm_server.log) -> step 05 skipped")
                    return
                time.sleep(10)
        log.info("LLM ready: %s", C["model"])
        run(cfg, paths, log, reg, data, ex, sets, llm, arrays)


def run(cfg, paths, log, reg, data, ex, sets, llm, arrays):
    C, e = cfg["llm"], cfg["explain"]
    rng = np.random.default_rng(e["bootstrap_seed"] + 5)
    explained = sorted({st for (m, h, st) in sets if m == "jps_t"})
    y = arrays["y"]
    pos = [s for s in explained if y[s] == 1]
    neg = [s for s in explained if y[s] == 0]
    npos = min(len(pos), C["n_stays"] // 2)
    stays = np.sort(np.concatenate([rng.choice(pos, npos, replace=False),
                                    rng.choice(neg, min(len(neg), C["n_stays"] - npos), replace=False)])).astype(int)
    risk_bins = C.get("risk_bins", [0.05, 0.20])
    jobs = []
    for h in C["horizons"]:
        hi = cfg["horizons"].index(h)
        for st in stays:
            cid = data.cid[hi, int(st)].cpu().numpy()
            tokens = [int(c) for c in cid if c > 0]
            cert = sets[("jps_t", h, int(st))]
            shap = sets[("shapley", h, int(st))]
            p = cert["prob"]
            cat = N.risk_category(p, risk_bins)
            S_cids = [c for c in cert["rank_cid"] if any(c == sc for _, sc in cert["S"])]
            k = len(S_cids)
            conds = {"certified": S_cids, "shapley_topk": shap["rank_cid"][:k], "free": tokens}
            record_groups = {g for c in tokens for g in N.groups_of(reg.features[reg.concept_feature[c]]["name"])}
            for cond in C["conditions"]:
                shown_c = conds[cond]
                items, shown = [], {}
                for j, c in enumerate(shown_c):
                    name, desc, lv = N.describe(reg, c)
                    items.append((f"E{j + 1}", desc))
                    shown[f"E{j + 1}"] = (name, lv, c)
                jobs.append(dict(stay=int(st), horizon=h, hi=hi, cond=cond, p=p, cat=cat, shown=shown,
                                 record_groups=record_groups, S=set(S_cids), y=float(y[st]),
                                 prompt=N.prompt(cond, h, p, cat, items)))

    def call(j):
        out, sec = None, 0.0
        for _ in range(2):                                     # one retry on unparsable output
            try:
                raw, sec = llm.chat(N.SYSTEM, j["prompt"], N.SCHEMA)
            except Exception as exc:                           # server error -> recorded as parse failure
                raw = f"ERROR {exc}"
            summary, claims = N.parse(raw)
            out = (raw, summary, claims, sec)
            if claims is not None:
                break
        return out

    with Timer(log, f"LLM narratives ({len(jobs)} calls)"):
        with ThreadPoolExecutor(max_workers=C.get("concurrency", 16)) as pool:
            res = list(pool.map(call, jobs))
    rows, store = [], []
    masks = []
    for j, (raw, summary, claims, sec) in zip(jobs, res):
        shown2 = {k: (v[0], v[1]) for k, v in j["shown"].items()}
        m, ref = N.check(summary, claims, shown2, j["record_groups"], j["cat"])
        ref_cids = {j["shown"][i][2] for i in ref if i in j["shown"]}
        m["coverage_of_certified"] = len(ref_cids & j["S"]) / max(len(j["S"]), 1)
        cid = data.cid[j["hi"], j["stay"]].cpu().numpy()
        masks.append(np.array([c > 0 and int(c) in ref_cids for c in cid], np.float32))
        rows.append({"stay": j["stay"], "subject": int(arrays["subject_id"][j["stay"]]), "horizon": j["horizon"],
                     "condition": j["cond"], "y": j["y"], "latency_s": sec, "n_shown": len(j["shown"]), **m})
        store.append({"stay": j["stay"], "horizon": j["horizon"], "condition": j["cond"], "raw": raw})
    # narrative sufficiency on the GPU
    df = pd.DataFrame(rows)
    df["narrative_sufficient"] = np.nan
    for h in C["horizons"]:
        hi = cfg["horizons"].index(h)
        sel = np.where(df["horizon"].to_numpy() == h)[0]
        stays = df["stay"].to_numpy()[sel]
        c, d, z = data.batch(hi, stays)
        mk = torch.as_tensor(np.stack([masks[i] for i in sel]), device=c.device)
        with torch.no_grad():
            full = m_logits(ex, c, d, z, None)
            part = m_logits(ex, c, d, z, mk)
        ok = ((part - full).abs() <= e["epsilon_logit"]).float().cpu().numpy()
        df.loc[sel, "narrative_sufficient"] = np.where(df.loc[sel, "parse_ok"] == 1, ok, np.nan)
    df.to_parquet(paths.processed / "narrative_rows.parquet", index=False)
    pd.DataFrame(store).to_parquet(paths.processed / "narratives_raw.parquet", index=False)   # server only

    out = []
    for h, g in df.groupby("horizon"):
        for mtr in METRICS + ["latency_s", "n_shown", "n_claims"]:
            if mtr not in g:
                continue
            piv = g.pivot(index="stay", columns="condition", values=mtr)
            grp = g.drop_duplicates("stay").set_index("stay").loc[piv.index, "subject"].to_numpy()
            est, diff = cluster_boot({k: piv[k].to_numpy(dtype=float) for k in piv}, grp, e["bootstrap_n"],
                                     e["bootstrap_seed"], ref="certified" if "certified" in piv else None)
            for cond, (mu, lo, hi_) in est.items():
                dd = diff.get(cond, (np.nan,) * 3)
                out.append({"horizon": h, "metric": mtr, "condition": cond, "mean": mu, "lo": lo, "hi": hi_,
                            "n": int(np.isfinite(piv[cond]).sum()), "certified_minus_condition": dd[0],
                            "diff_lo": dd[1], "diff_hi": dd[2]})
    (paths.results / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(paths.results / "tables" / "E5_narratives.csv", index=False)
    log.info("narratives:\n%s", df.groupby(["horizon", "condition"])[METRICS].mean().round(3).to_string())


def m_logits(ex, c, d, z, mask):
    return ex.m(c, d, z, mask)


if __name__ == "__main__":
    main()
