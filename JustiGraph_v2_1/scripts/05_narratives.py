#!/usr/bin/env python
"""Step 05 (E5): narratives of the LOCAL LLM with enforced citations, evidence coverage, mentions and directions.

Visits: explained in version 2, but of patients whose visits were NOT used for the version-2 narratives, because the
checks were redesigned after those results had been seen. Conditions as in version 2 (certified = JPS-T set).
Every draft with a problem (narrative.problems) is sent back with the reasons, at most llm.max_attempts drafts; then
narrative.repair replaces what is still wrong by the evidence descriptions. "free" is never corrected.
Tables:
  E5_narratives          first draft (draft_*), final text (final_*) and the effort of the correction
  E5_detectors_on_v2     version-2 narratives judged by the version-2 and the version-2.1 detector
Narrative sufficiency: the evidence the text refers to must pass the robust-sufficiency test of the certificate.
Narratives and the claims drawn for the manual check stay on the server; only aggregates are exported.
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
from justigraph.common import Paths, Timer, config_from_args, device, parser, read_json, setup_logging, write_json  # noqa: E402
from justigraph.explain import Explainer  # noqa: E402
from justigraph.llm import LocalLLM, VLLMServer  # noqa: E402
from justigraph.registry import Registry  # noqa: E402
from justigraph.stats import boot_rows  # noqa: E402
from justigraph.train import Data, load  # noqa: E402

TEXT = ["invalid_citation", "uncited_claim", "evidence_omitted", "unsupported_mention", "absent_finding", "direction_error",
        "direction_opposite", "risk_category_error", "coverage_of_shown", "n_claims", "narrative_sufficient",
        "narrative_robust_rate", "narrative_point_sufficient"]
METRICS = (["llm_text", "shown_certified", "n_shown", "parse_ok", "rejected_first", "accepted_after_rewriting", "repaired",
            "claims_from_description", "n_attempts", "latency_s"] + [f"{w}_{m}" for w in ("draft", "final") for m in TEXT])
# (part, whole): the rate of the part is blanked if whole - part would reveal fewer than min_cell visits
PARTS = [("accepted_after_rewriting", "rejected_first"), ("repaired", "rejected_first")] + [
    (f"{w}_{a}", f"{w}_{b}") for w in ("draft", "final", "new", "v2")
    for a, b in (("direction_opposite", "direction_error"), ("absent_finding", "unsupported_mention"))]
OLD_NEW = ["unsupported_mention", "absent_finding", "direction_error"]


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
    cert = read_json(paths.results / "certificate.json")       # epsilon and robust_p of version 2
    cfg["explain"].update(epsilon_logit=cert["epsilon_logit"], robust_p=cert["robust_p"], delta_logit=cert["delta_logit"])
    ex = Explainer(m0, data, cfg, dev)
    with open(paths.v2_processed / "explanations.pkl", "rb") as fh:
        sets = pickle.load(fh)
    v2 = pd.read_parquet(paths.v2_processed / "narrative_rows.parquet")
    compare_detectors(cfg, paths, log, reg, data, sets, v2, arrays)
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
        run(cfg, paths, log, reg, data, ex, sets, llm, arrays, set(v2["subject"]))


def members(x):
    """Concept ids of an explanation set, most important first."""
    return [c for f, c in zip(x["rank_fid"], x["rank_cid"]) if (f, c) in x["S"]]


def job(cfg, reg, data, sets, st, h, cond):
    """What the LLM is shown for one visit, decision time and condition."""
    hi = cfg["horizons"].index(h)
    cid = data.cid[hi, int(st)].cpu().numpy()
    tokens = [int(c) for c in cid if c > 0]
    jps, shap, pru = (sets[(m, h, int(st))] for m in ("jps_t", "shapley", "shapley_prune"))
    cids = {"certified": members(jps), "shapley_cert": members(shap), "shapley_prune": members(pru),
            "shapley_topk": shap["rank_cid"][: len(jps["S"])], "free": tokens}[cond]
    src = {"certified": jps, "shapley_cert": shap, "shapley_prune": pru}.get(cond)
    p = jps["prob"]
    cat = N.risk_category(p, cfg["llm"]["risk_bins"])
    items, shown, node = [], {}, {}
    for j, c in enumerate(cids):
        name, desc, lv = N.describe(reg, c)
        items.append((f"E{j + 1}", desc))
        shown[f"E{j + 1}"], node[f"E{j + 1}"] = (name, lv), c
    return dict(stay=int(st), horizon=h, hi=hi, cond=cond, cat=cat, shown=shown, node=node, items=items,
                record_groups={g for c in tokens for g in N.groups_of(reg.features[reg.concept_feature[c]]["name"])},
                certified=float(src["status"] == "certified") if src else np.nan, prompt=N.prompt(cond, h, p, cat, items))


def protect_parts(t, df, k):
    num = ["mean", "lo", "hi", "n_events", "n_non_events", "ref_minus_method", "diff_lo", "diff_hi"]
    for a, b in PARTS:
        if not {a, b} <= set(df.columns):
            continue
        d = (df[b] - df[a]).groupby([df["horizon"], df["condition"]]).sum()
        for (h, c), v in d.items():
            if 1 <= v < k:
                row = (t["horizon"] == h) & (t["metric"] == a)
                t.loc[row & (t["condition"] == c), num] = np.nan
                if c == "certified":                                # differences to it would reveal it
                    t.loc[row, num[-3:]] = np.nan
    return t


def boot_table(df, metrics, cfg, path):
    out = []
    for h, g in df.groupby("horizon"):
        grp = g.drop_duplicates("stay").set_index("stay")["subject"]
        for mtr in metrics:
            piv = g.pivot(index="stay", columns="condition", values=mtr)
            for r in boot_rows(piv, grp.loc[piv.index].to_numpy(), cfg, "certified", "condition"):
                out.append({"horizon": h, "metric": mtr, **r})
    path.parent.mkdir(parents=True, exist_ok=True)
    t = protect_parts(pd.DataFrame(out), df, cfg["min_cell"])
    t.rename(columns={"ref_minus_method": "certified_minus_condition"}).to_csv(path, index=False)


def compare_detectors(cfg, paths, log, reg, data, sets, v2, arrays):
    """Both detectors on the final texts of version 2 (no LLM needed)."""
    raw = pd.read_parquet(paths.v2_processed / "narratives_raw.parquet")
    rows = []
    for r in raw.itertuples():
        claims = json.loads(r.final) if r.final else None
        if not claims:
            continue
        j = job(cfg, reg, data, sets, r.stay, r.horizon, r.condition)
        summary = N.parse(r.drafts[-1])[0] if r.condition == "free" and len(r.drafts) else None
        old, _ = N.check_v2(summary, claims, j["shown"], j["record_groups"], j["cat"])
        new, _ = N.check(summary, claims, j["shown"], j["record_groups"], j["cat"])
        row = {"stay": r.stay, "subject": int(arrays["subject_id"][r.stay]), "horizon": r.horizon, "condition": r.condition,
               "new_direction_opposite": new["direction_opposite"], "new_evidence_omitted": new["evidence_omitted"]}
        for m in OLD_NEW:
            row.update({f"v2_{m}": old[m], f"new_{m}": new[m]})
        rows.append(row)
    df = pd.DataFrame(rows)
    mets = [c for c in df if c.startswith(("v2_", "new_"))]
    boot_table(df, mets, cfg, paths.results / "tables" / "E5_detectors_on_v2.csv")
    log.info("both detectors on the version-2 texts:\n%s", df.groupby(["condition", "horizon"])[mets].mean().round(3).T.to_string())


def narrate(llm, C, j):
    """One narrative: draft, then rejection and rewriting while a problem is found, then repair."""
    r = dict(raw=[], first=None, first_summary=None, summary=None, claims=None, sec=0.0, attempts=0, rejected=0.0, repaired=0.0)
    if not j["shown"]:
        return r                                                    # nothing to explain -> no LLM call
    enforce = j["cond"] != "free"
    msgs = [{"role": "system", "content": N.SYSTEM}, {"role": "user", "content": j["prompt"]}]
    best = None
    for a in range(C["max_attempts"] if enforce else 2):
        try:
            raw, sec = llm.chat(msgs, N.schema(j["cond"], list(j["shown"]) if enforce and a > 0 else None))
        except Exception as exc:                                    # server error -> counts as an unparsable draft
            raw, sec = f"ERROR {exc}", 0.0
        r["raw"].append(raw)
        r["sec"] += sec
        r["attempts"] += 1
        summary, claims = N.parse(raw)
        if a == 0:
            r["first"], r["first_summary"] = claims, summary
        if not enforce:
            r["summary"], r["claims"] = summary, claims
            if claims is not None:
                return r
            continue
        err = N.problems(claims, j["shown"], j["items"])
        if claims and (best is None or len(err) < best[0]):
            best = (len(err), claims)
        if not err:
            r["claims"] = claims
            return r
        r["rejected"] = max(r["rejected"], float(a == 0))
        if not raw.startswith("ERROR"):
            msgs = msgs[:2] + [{"role": "assistant", "content": raw}, {"role": "user", "content": N.feedback(err, j["shown"])}]
    if enforce:
        r["claims"], r["repaired"] = N.repair(best[1] if best else None, j["shown"], j["items"]), 1.0
    return r


def review_sample(cfg, jobs, res, rng):
    """Claims for the manual check of the detector: flagged and unflagged claims of first drafts, and final claims.
    Only the certified and shapley_prune conditions; at most one claim per patient visit, time and kind."""
    pool = {"flagged": [], "passed": [], "final": []}
    for j, r in zip(jobs, res):
        if j["cond"] not in ("certified", "shapley_prune"):
            continue
        for which, claims in (("draft", r["first"]), ("final", r["claims"])):
            for c in claims or []:
                q = N.claim_issues(c, j["shown"])
                if c.get("from_description"):
                    continue
                hit = bool(q["direction"] or q["outside"])
                pool["final" if which == "final" else ("flagged" if hit else "passed")].append(dict(
                    stay=j["stay"], text=c["text"], cited=[i for i in c["evidence_ids"] if i in j["shown"]],
                    evidence=[f"{i}: {d}" for i, d in j["items"]], flag_direction=bool(q["direction"]),
                    flag_mention=bool(q["outside"])))
    out = []
    for kind, n in cfg["llm"]["review"].items():
        p = pool[kind]
        for k in rng.permutation(len(p))[:n]:
            out.append(dict(p[k], kind=kind, pool_size=len(p)))
    return [out[k] for k in rng.permutation(len(out))]


def run(cfg, paths, log, reg, data, ex, sets, llm, arrays, used_subjects):
    C, e = cfg["llm"], cfg["explain"]
    rng = np.random.default_rng(e["bootstrap_seed"] + 55)
    y, subj = arrays["y"], arrays["subject_id"]
    free = sorted({st for (m, h, st) in sets if m == "jps_t" and int(subj[st]) not in used_subjects})
    pos, neg = [s for s in free if y[s] == 1], [s for s in free if y[s] == 0]
    npos = min(len(pos), C["n_stays"] // 2)
    stays = np.sort(np.concatenate([rng.choice(pos, npos, replace=False),
                                    rng.choice(neg, min(len(neg), C["n_stays"] - npos), replace=False)])).astype(int)
    log.info("%d new visits (%d with ACS); %d visits of version-2 narrative patients excluded", len(stays), npos,
             len({st for (m, h, st) in sets if m == "jps_t"}) - len(free))
    jobs = [job(cfg, reg, data, sets, st, h, cond) for h in C["horizons"] for st in stays for cond in C["conditions"]]
    with Timer(log, f"LLM narratives ({len(jobs)} texts)"):
        with ThreadPoolExecutor(max_workers=C.get("concurrency", 16)) as pool:
            res = list(pool.map(lambda j: narrate(llm, C, j), jobs))
    rows, store, refs = [], [], {"draft": [], "final": []}
    for j, r in zip(jobs, res):
        row = {"stay": j["stay"], "subject": int(subj[j["stay"]]), "horizon": j["horizon"], "condition": j["cond"],
               "n_shown": len(j["shown"]), "shown_certified": j["certified"], "llm_text": float(r["attempts"] > 0)}
        for which, summary, claims in (("draft", r["first_summary"], r["first"]), ("final", r["summary"], r["claims"])):
            ref = set()
            if r["attempts"]:
                m, ref = N.check(summary, claims, j["shown"], j["record_groups"], j["cat"])
                row.update({f"{which}_{k}": v for k, v in m.items() if k in TEXT})
                row["parse_ok" if which == "final" else "draft_parse_ok"] = m["parse_ok"]
                if which == "final" and j["cond"] != "free":
                    row["claims_from_description"] = m["claims_from_description"]
            refs[which].append({j["node"][i] for i in ref})
        if r["attempts"]:
            row.update(latency_s=r["sec"], n_attempts=r["attempts"])
            if j["cond"] != "free":
                row.update(rejected_first=r["rejected"], repaired=r["repaired"],
                           accepted_after_rewriting=float(r["rejected"] and not r["repaired"]))
        rows.append(row)
        store.append({"stay": j["stay"], "horizon": j["horizon"], "condition": j["cond"], "drafts": r["raw"],
                      "final": json.dumps(r["claims"])})
    df = pd.DataFrame(rows)
    df = df.reindex(columns=list(dict.fromkeys(["stay", "subject", "horizon", "condition", "draft_parse_ok"] + METRICS)))
    # narrative sufficiency on the GPU
    for which in ("draft", "final"):
        ok = df["draft_parse_ok" if which == "draft" else "parse_ok"] == 1
        for h in C["horizons"]:
            sel = np.where((df["horizon"] == h) & ok)[0]
            for s in range(0, len(sel), cfg["compute"]["explain_batch"]):
                b = sel[s:s + cfg["compute"]["explain_batch"]]
                c, d, z = data.batch_trim(cfg["horizons"].index(h), df["stay"].to_numpy()[b])
                cn = c.cpu().numpy()
                S = torch.as_tensor(np.array([[x > 0 and int(x) in refs[which][i] for x in cn[k]] for k, i in enumerate(b)]),
                                    device=c.device)
                valid = c > 0
                full = ex.logits(c, d, z, valid.unsqueeze(1), exact=True).squeeze(1)
                point = (ex.logits(c, d, z, S.unsqueeze(1), exact=True).squeeze(1) - full).abs() <= ex.eps
                rate = ex.pass_rate(c, d, z, S, full, ex.contexts(valid, ex.n_audit), exact=True)
                df.loc[b, f"{which}_narrative_point_sufficient"] = point.float().cpu().numpy()
                df.loc[b, f"{which}_narrative_robust_rate"] = rate.cpu().numpy()
                df.loc[b, f"{which}_narrative_sufficient"] = (point & (rate >= ex.p)).float().cpu().numpy()
    df.to_parquet(paths.processed / "narrative_rows.parquet", index=False)
    pd.DataFrame(store).to_parquet(paths.processed / "narratives_raw.parquet", index=False)   # server only
    write_json(paths.processed / "review_claims.json", review_sample(cfg, jobs, res, rng))     # server only
    boot_table(df, METRICS, cfg, paths.results / "tables" / "E5_narratives.csv")
    log.info("narratives:\n%s", df.groupby(["condition", "horizon"])[METRICS].mean().round(3).T.to_string())


if __name__ == "__main__":
    main()
