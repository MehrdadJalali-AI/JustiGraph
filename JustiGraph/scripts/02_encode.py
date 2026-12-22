#!/usr/bin/env python
"""Step 02: evidence-graph encoding (bins fit on TRAIN, pooled over horizons). Output: encoded.npz, registry.json"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from justigraph.common import Paths, config_from_args, parser, setup_logging, write_json  # noqa: E402
from justigraph.registry import TYPES, Registry, encode_horizon, merge_values, train_values  # noqa: E402


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("02_encode", cfg, paths)
    stays = pd.read_parquet(paths.processed / "stays.parquet")
    states = {h: pd.read_parquet(paths.processed / f"state_{h}.parquet") for h in cfg["horizons"]}
    reg = Registry.fit(merge_values([train_values(stays, s) for s in states.values()]), cfg["encode"]["n_bins"])
    log.info("registry: %d evidence features, %d concept nodes", len(reg.features), reg.n_concepts - 1)
    write_json(paths.processed / "registry.json", reg.to_json())
    arrays = {"stay_id": stays["stay_id"].to_numpy(np.int64), "subject_id": stays["subject_id"].to_numpy(np.int64),
              "split": stays["split"].to_numpy(str), "y": stays["y"].to_numpy(np.float32)}
    rows = []
    for h, st in states.items():
        enc = encode_horizon(stays, st, reg, cfg["encode"]["max_tokens"], log)
        for k, v in enc.items():
            arrays[f"{k}_{h}"] = v
        n = (enc["cid"] > 0).sum(1)
        types = reg.concept_type[enc["cid"][enc["cid"] > 0]]
        row = {"horizon": h, "visits": len(n), "evidence_nodes_mean": float(n.mean()),
               "evidence_nodes_median": float(np.median(n)), "evidence_nodes_p90": float(np.percentile(n, 90))}
        for t in range(1, len(TYPES)):
            row[f"share_{TYPES[t]}"] = float((types == t).mean())
        rows.append(row)
        log.info("%s", row)
    np.savez_compressed(paths.processed / "encoded.npz", **arrays)
    (paths.results / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(paths.results / "tables" / "graph_summary.csv", index=False)
    pd.DataFrame([{k: f[k] for k in ("name", "type", "binary", "n_bins")} for f in reg.features]).to_csv(
        paths.results / "tables" / "evidence_features.csv", index=False)


if __name__ == "__main__":
    main()
