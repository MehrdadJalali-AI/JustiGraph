#!/usr/bin/env python
"""Step 00: checks that the version-1 outputs needed here exist, that the loaded models reproduce the version-1
predictions, and copies the version-1 aggregate tables (discrimination, graph summary) into this run's results."""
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

TABLES = ["discrimination.csv", "discrimination_graph_seed_summary.csv", "calibration_deciles.csv",
          "graph_summary.csv", "evidence_features.csv"]


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("00_check", cfg, paths)
    dev = device(cfg)
    log.info("device=%s | version-1 run: %s", dev, paths.src_processed)
    hint = "Run version 1 first, or set project.source_tag / paths.source_out_root."
    reg = Registry.from_json(read_json(require(paths.src_processed / "registry.json", hint)))
    with np.load(require(paths.src_processed / "encoded.npz", hint), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    H, seeds = cfg["horizons"], cfg["project"]["seeds"]
    data = Data(arrays, H, dev)
    idx = np.where(arrays["split"] == cfg["explain"]["split"])[0]
    worst = 0.0
    with np.load(require(paths.src_processed / "predictions.npz", hint), allow_pickle=False) as old:
        for name in [f"graph_main_s{s}" for s in seeds] + [f"graph_no_removal_training_s{seeds[0]}"]:
            m = load(require(paths.src_checkpoints / f"{name}.pt", hint), reg, cfg, len(H), dev)
            for hi, h in enumerate(H):
                p = torch.sigmoid(predict(m, data, hi, idx)).float().cpu().numpy()
                worst = max(worst, float(np.abs(p - old[f"{name}__{h}"][idx]).max()))
    log.info("largest difference to the version-1 predictions: %.2e", worst)
    if worst > 1e-3:
        raise SystemExit("The loaded models do not reproduce the version-1 predictions; stopping.")
    tab = paths.results / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    for t in TABLES:
        if (paths.src_results / "tables" / t).exists():
            shutil.copy2(paths.src_results / "tables" / t, tab / t)
        else:
            log.warning("version-1 table not found: %s", t)
    write_json(paths.results / "check.json", {"max_abs_probability_difference_to_v1": worst})


if __name__ == "__main__":
    main()
