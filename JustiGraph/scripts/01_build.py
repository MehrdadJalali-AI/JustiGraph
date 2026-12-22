#!/usr/bin/env python
"""Step 01: labs stream (once), time-anchored evidence tables for every horizon.
Outputs (outputs/processed/<tag>/): labs.parquet, stays.parquet, state_<H>.parquet"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shutil  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from justigraph import data as DS  # noqa: E402
from justigraph.common import Paths, Timer, config_from_args, parser, setup_logging, write_json  # noqa: E402


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("01_build", cfg, paths)
    c = pd.read_parquet(paths.prev / "cohort_final.parquet")
    lim = cfg.get("limit_subjects")
    if lim:
        keep = np.random.default_rng(0).choice(c["subject_id"].unique(), min(lim, c["subject_id"].nunique()), replace=False)
        c = c[c["subject_id"].isin(keep)]
        log.warning("SUBSAMPLED to %d subjects (smoke run)", lim)
    c = c.sort_values("stay_id").reset_index(drop=True)
    log.info("cohort: %d stays, %d patients, %d positives", len(c), c["subject_id"].nunique(), int(c[cfg["label"]].sum()))

    cache = paths.processed / "labs.parquet"
    reuse = paths.root / cfg["labs"].get("reuse_cache", "")
    if not cache.exists() and cfg["labs"].get("reuse_cache") and reuse.exists() and not lim:
        shutil.copy2(reuse, cache)
        log.info("lab stream copied from %s (same item list)", reuse)
    if cache.exists():
        labs = pd.read_parquet(cache)
    else:
        with Timer(log, "labevents stream"):
            ids = sorted({i for v in cfg["labs"]["items"].values() for i in v})
            labs = DS.stream_labevents(paths, ids, c["subject_id"].unique(), log)
        labs.to_parquet(cache, index=False)
    ids = {i for v in cfg["labs"]["items"].values() for i in v}
    labs = DS.lab_values(labs[labs["itemid"].isin(ids)], cfg)
    log.info("lab rows with value: %d (censored parsed: %d)", int(labs["val"].notna().sum()), int((labs["censored"] != 0).sum()))

    with Timer(log, "ECG machine measurements"):
        ecgmm = DS.ecg_measurements(paths, c["index_study_id"].dropna().to_numpy(), cfg["ecg"]["measurement_missing_sentinel"])
        tools = DS.ecg_tool_flags(paths)
    stays = c[["stay_id", "subject_id", "split", "t_arr", "t_ecg_index", *cfg["horizons"]]].copy()
    stays["y"] = c[cfg["label"]].astype(int).to_numpy()
    stays.to_parquet(paths.processed / "stays.parquet", index=False)
    summary = {}
    for h in cfg["horizons"]:
        with Timer(log, f"evidence {h}"):
            st = DS.state_table(c, labs, h, paths, cfg, ecgmm, tools)
        st.to_parquet(paths.processed / f"state_{h}.parquet", index=False)
        feats = [x for x in st.columns if x != "stay_id" and not x.startswith("dt__")]
        summary[h] = {"features": len(feats), "mean_present": float(st[feats].notna().sum(1).mean())}
        log.info("%s: %s", h, summary[h])
    write_json(paths.processed / "build_summary.json", summary)


if __name__ == "__main__":
    main()
