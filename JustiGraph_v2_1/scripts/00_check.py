#!/usr/bin/env python
"""Step 00: checks the version-1 and version-2 files this supplement reads, that the loaded model gives the version-1
predictions and that the version-2 sets belong to this data, and copies the aggregate version-1/2 tables that are
exported again unchanged."""
import pickle
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from justigraph.common import Paths, config_from_args, device, parser, read_json, require, setup_logging  # noqa: E402
from justigraph.common import write_json  # noqa: E402
from justigraph.registry import Registry  # noqa: E402
from justigraph.train import Data, load, predict  # noqa: E402

TABLES = ["discrimination.csv", "discrimination_graph_seed_summary.csv", "calibration_deciles.csv", "graph_summary.csv",
          "evidence_features.csv", "E1_calibration.csv", "E3_stability.csv", "E4_removal_training.csv"]


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("00_check", cfg, paths)
    dev = device(cfg)
    log.info("device=%s | version 1: %s | version 2: %s", dev, paths.src_processed, paths.v2_processed)
    hint = "Run versions 1 and 2 first, or set project.source_tag / project.v2_tag."
    reg = Registry.from_json(read_json(require(paths.src_processed / "registry.json", hint)))
    with np.load(require(paths.src_processed / "encoded.npz", hint), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    H, s0 = cfg["horizons"], cfg["project"]["seeds"][0]
    data = Data(arrays, H, dev)
    m = load(require(paths.src_checkpoints / f"graph_main_s{s0}.pt", hint), reg, cfg, len(H), dev)
    idx = np.where(np.isin(arrays["split"], ["test", "test_temporal"]))[0]
    worst = 0.0
    with np.load(require(paths.src_processed / "predictions.npz", hint), allow_pickle=False) as old:
        new = {h: torch.sigmoid(predict(m, data, hi, idx)).float().cpu().numpy() for hi, h in enumerate(H)}
        worst = max(float(np.abs(new[h] - old[f"graph_main_s{s0}__{h}"][idx]).max()) for h in H)
    log.info("largest difference to the version-1 predictions: %.2e", worst)
    if worst > 1e-3:
        raise SystemExit("The loaded model does not reproduce the version-1 predictions; stopping.")
    require(paths.src_processed / "stays.parquet", hint)
    for f in ("explain_rows.parquet", "narrative_rows.parquet", "narratives_raw.parquet"):
        require(paths.v2_processed / f, hint)
    cert = read_json(require(paths.v2_results / "certificate.json", hint))
    with open(require(paths.v2_processed / "explanations.pkl", hint), "rb") as fh:
        sets = pickle.load(fh)
    at = {int(i): k for k, i in enumerate(idx)}
    gap = max(abs(v["prob"] - new[h][at[st]]) for (mth, h, st), v in sets.items() if mth == "jps_t")
    log.info("version-2 certificate: %s | largest difference to the version-2 probabilities: %.2e", cert, gap)
    if gap > 1e-2:
        raise SystemExit("The version-2 sets do not belong to this model and data; stopping.")
    tab = paths.results / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    for t in TABLES if cfg["project"]["run_tag"] != "temporal" else []:
        for src in (paths.v2_results, paths.src_results):
            if (src / "tables" / t).exists():
                shutil.copy2(src / "tables" / t, tab / t)
                break
        else:
            log.warning("table not found: %s", t)
    write_json(paths.results / "certificate.json", cert)
    write_json(paths.results / "check.json", {"max_abs_probability_difference_to_v1": worst,
                                              "max_abs_probability_difference_to_v2_sets": float(gap)})


if __name__ == "__main__":
    main()
