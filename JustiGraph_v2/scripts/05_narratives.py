#!/usr/bin/env python
"""Step 05 (E5): verifiable LLM narratives with a LOCAL open-weights model (vLLM on the GPU, 127.0.0.1).

For each sampled visit and horizon the LLM explains the fixed model estimate under five conditions:
  certified      evidence = the certified JPS-T set, citations required and enforced
  shapley_cert   evidence = the shortest Shapley prefix that meets the SAME certificate (its own sufficient size),
                 citations required and enforced: the fair comparison
  shapley_prune  the same after pruning, i.e. Shapley with the post-processing of JPS
  shapley_topk   evidence = as many top Shapley nodes as the JPS-T set has (same reading load), citations enforced
  free           all evidence at that time, citations optional, nothing enforced
Visits whose set is empty (status "baseline") get a fixed sentence instead of an LLM text; in version 1 these empty
sets made the LLM invent an ID, which was the source of the invalid citations.
Deterministic checks (justigraph/narrative.py) and NARRATIVE SUFFICIENCY: the evidence the narrative refers to must
pass the robust-sufficiency test of the certificate. Narratives stay on the server; only aggregates are exported.
"""
import json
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
from justigraph.stats import boot_rows  # noqa: E402
from justigraph.train import Data, load  # noqa: E402

METRICS = ["llm_text", "shown_certified", "parse_ok", "first_invalid_citation", "first_uncited_claim", "rejected_first",
           "repaired", "written_from_descriptions", "invalid_citation", "uncited_claims", "unsupported_mention",
           "absent_finding", "direction_error", "risk_category_error", "narrative_sufficient", "narrative_robust_rate",
           "narrative_point_sufficient", "coverage_of_shown", "n_attempts", "n_claims", "n_shown", "latency_s"]


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("05_narratives", cfg, paths)
    C = cfg["llm"]
    if not C["enabled"]:
        log.info("llm.enabled=false -> skipped")
        return
    dev = device(cfg)
    reg = Registry.from_json(read_json(paths.src_processed / "registry.json"))
    with np.load(paths.src_processed / "encoded.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    H = cfg["horizons"]
    data = Data(arrays, H, dev)
    seeds = cfg["project"]["seeds"]
    m0 = load(paths.src_checkpoints / f"graph_main_s{seeds[0]}.pt", reg, cfg, len(H), dev)
    cert = read_json(paths.results / "certificate.json")       # epsilon and robust_p used in step 04
    cfg["explain"].update(epsilon_logit=cert["epsilon_logit"], robust_p=cert["robust_p"])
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


def members(x):
    """Concept ids of an explanation set, most important first."""
    return [c for f, c in zip(x["rank_fid"], x["rank_cid"]) if (f, c) in x["S"]]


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
            jps, shap = sets[("jps_t", h, int(st))], sets[("shapley", h, int(st))]
            p = jps["prob"]
            cat = N.risk_category(p, risk_bins)
            pru = sets[("shapley_prune", h, int(st))]
            conds = {"certified": members(jps), "shapley_cert": members(shap), "shapley_prune": members(pru),
                     "shapley_topk": shap["rank_cid"][: len(jps["S"])], "free": tokens}
            certified = {k: v["status"] == "certified"
                         for k, v in (("certified", jps), ("shapley_cert", shap), ("shapley_prune", pru))}
            record_groups = {g for c in tokens for g in N.groups_of(reg.features[reg.concept_feature[c]]["name"])}
            for cond in C["conditions"]:
                items, shown = [], {}
                for j, c in enumerate(conds[cond]):
                    name, desc, lv = N.describe(reg, c)
                    items.append((f"E{j + 1}", desc))
                    shown[f"E{j + 1}"] = (name, lv, c)
                jobs.append(dict(stay=int(st), horizon=h, hi=hi, cond=cond, p=p, cat=cat, shown=shown, items=items,
                                 record_groups=record_groups, y=float(y[st]), certified=certified.get(cond, np.nan),
                                 prompt=N.prompt(cond, h, p, cat, items)))

    def call(j):
        """One narrative: draft, then rejection and retry while the citations are wrong, then repair."""
        r = dict(raw=[], summary=None, claims=None, sec=0.0, attempts=0, first=None, repaired=0.0, template=0.0)
        if not j["shown"]:
            return r                                                # nothing to explain -> no LLM call
        enforce = j["cond"] != "free"
        msgs = [{"role": "system", "content": N.SYSTEM}, {"role": "user", "content": j["prompt"]}]
        for a in range(C["max_attempts"]):
            try:
                raw, sec = llm.chat(msgs, N.schema(j["cond"], list(j["shown"]) if enforce and a > 0 else None))
            except Exception as exc:                                # server error -> counts as an unparsable draft
                raw, sec = f"ERROR {exc}", 0.0
            r["raw"].append(raw)
            r["sec"] += sec
            r["attempts"] += 1
            r["summary"], r["claims"] = N.parse(raw)
            err = N.citation_errors(r["claims"], j["shown"])
            if a == 0:
                r["first"] = r["claims"]
            if not err or (not enforce and r["claims"] is not None):
                return r
            if not raw.startswith("ERROR"):
                msgs = msgs[:2] + [{"role": "assistant", "content": raw},
                                   {"role": "user", "content": N.feedback(err, j["shown"])}]
        if enforce:
            r["claims"], tmpl = N.repair(r["claims"], j["shown"], j["items"])
            r["repaired"], r["template"] = 1.0, float(tmpl)
        return r

    with Timer(log, f"LLM narratives ({len(jobs)} texts)"):
        with ThreadPoolExecutor(max_workers=C.get("concurrency", 16)) as pool:
            res = list(pool.map(call, jobs))
    rows, store, refs = [], [], []
    for j, r in zip(jobs, res):
        row = {"stay": j["stay"], "subject": int(arrays["subject_id"][j["stay"]]), "horizon": j["horizon"],
               "condition": j["cond"], "y": j["y"], "n_shown": len(j["shown"]), "shown_certified": float(j["certified"]),
               "llm_text": float(r["attempts"] > 0)}
        ref_cids = set()
        if r["attempts"]:
            m, ref = N.check(r["summary"], r["claims"], {k: v[:2] for k, v in j["shown"].items()}, j["record_groups"],
                             j["cat"])
            ref_cids = {j["shown"][i][2] for i in ref}
            first = r["first"]
            if first is not None:
                m["first_invalid_citation"] = float(any(i not in j["shown"] for c in first for i in c["evidence_ids"]))
                m["first_uncited_claim"] = float(any(not c["evidence_ids"] for c in first))
            if j["cond"] != "free":
                m["rejected_first"] = float(bool(N.citation_errors(first, j["shown"])))
                m["repaired"], m["written_from_descriptions"] = r["repaired"], r["template"]
            m["coverage_of_shown"] = len(ref_cids) / len(j["shown"])
            row.update(m, latency_s=r["sec"], n_attempts=r["attempts"])
        rows.append(row)
        refs.append(ref_cids)
        store.append({"stay": j["stay"], "horizon": j["horizon"], "condition": j["cond"], "drafts": r["raw"],
                      "final": json.dumps(r["claims"])})
    # narrative sufficiency on the GPU
    df = pd.DataFrame(rows).reindex(columns=["stay", "subject", "horizon", "condition", "y"] + METRICS)
    for h in C["horizons"]:
        sel = np.where((df["horizon"] == h) & (df["parse_ok"] == 1))[0]
        for s in range(0, len(sel), cfg["compute"]["explain_batch"]):
            b = sel[s:s + cfg["compute"]["explain_batch"]]
            c, d, z = data.batch_trim(cfg["horizons"].index(h), df["stay"].to_numpy()[b])
            cn = c.cpu().numpy()
            S = torch.as_tensor(np.array([[x > 0 and int(x) in refs[i] for x in cn[k]] for k, i in enumerate(b)]),
                                device=c.device)
            valid = c > 0
            full = ex.logits(c, d, z, valid.unsqueeze(1), exact=True).squeeze(1)
            point = (ex.logits(c, d, z, S.unsqueeze(1), exact=True).squeeze(1) - full).abs() <= ex.eps
            rate = ex.pass_rate(c, d, z, S, full, ex.contexts(valid, ex.n_audit), exact=True)
            df.loc[b, "narrative_point_sufficient"] = point.float().cpu().numpy()
            df.loc[b, "narrative_robust_rate"] = rate.cpu().numpy()
            df.loc[b, "narrative_sufficient"] = (point & (rate >= ex.p)).float().cpu().numpy()
    df.to_parquet(paths.processed / "narrative_rows.parquet", index=False)
    pd.DataFrame(store).to_parquet(paths.processed / "narratives_raw.parquet", index=False)   # server only

    out = []
    for h, g in df.groupby("horizon"):
        grp = g.drop_duplicates("stay").set_index("stay")["subject"]
        for mtr in METRICS:
            piv = g.pivot(index="stay", columns="condition", values=mtr)
            for r in boot_rows(piv, grp.loc[piv.index].to_numpy(), cfg, "certified", "condition"):
                out.append({"horizon": h, "metric": mtr, **r})
    (paths.results / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).rename(columns={"ref_minus_method": "certified_minus_condition"}).to_csv(
        paths.results / "tables" / "E5_narratives.csv", index=False)
    log.info("narratives:\n%s", df.groupby(["condition", "horizon"])[METRICS].mean().round(3).T.to_string())


if __name__ == "__main__":
    main()
