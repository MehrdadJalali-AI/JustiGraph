#!/usr/bin/env python
"""Step 03: train the evidence-graph network (all horizons jointly; 3 seeds + removal-training ablation)
and the tabular baselines (gradient boosting, logistic regression); discrimination
and calibration on val / test / test_temporal with patient-level bootstrap CIs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from justigraph.common import Paths, Timer, config_from_args, device, parser, set_seed, setup_logging  # noqa: E402
from justigraph.registry import Registry  # noqa: E402
from justigraph.common import read_json  # noqa: E402
from justigraph.stats import boot_disc  # noqa: E402
from justigraph.train import Data, load, predict, train  # noqa: E402

SPLITS = ["val", "test", "test_temporal"]


def gbm_model(cfg, y, seed, log):
    g = cfg["baselines"]["gbm"]
    backend = g.get("backend", "histgb")
    if backend == "xgboost":
        import xgboost as xgb
        return xgb.XGBClassifier(n_estimators=g["max_iter"], learning_rate=g["learning_rate"], max_depth=6,
                                 tree_method="hist", device="cuda" if torch.cuda.is_available() else "cpu", subsample=0.8,
                                 colsample_bytree=0.8, random_state=seed, eval_metric="logloss"), "xgboost"
    if backend != "histgb":
        raise SystemExit(f"unknown baselines.gbm.backend: {backend} (histgb or xgboost)")
    from justigraph.hgb import hgb
    return hgb(y, seed, g["max_iter"], g["learning_rate"], g["max_leaf_nodes"]), "histgb"


def logreg(cfg):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=cfg["baselines"]["logreg"]["C"], max_iter=3000))


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("03_train", cfg, paths)
    dev = device(cfg)
    log.info("device=%s %s", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
    reg = Registry.from_json(read_json(paths.processed / "registry.json"))
    with np.load(paths.processed / "encoded.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    H = cfg["horizons"]
    data = Data(arrays, H, dev)
    seeds = cfg["project"]["seeds"]
    jobs = [("main", s) for s in seeds] + [(v, seeds[0]) for v in cfg["model"]["ablations"]]
    for variant, seed in jobs:
        out = paths.checkpoints / f"graph_{variant}_s{seed}.pt"
        if out.exists():
            log.info("skip %s (exists)", out.name)
            continue
        set_seed(seed)
        with Timer(log, f"train {variant} s{seed}"):
            model, best = train(data, reg, cfg, seed, variant, log)
        torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "variant": variant,
                    "seed": seed, "val_loss": best}, out)

    # ------------------------------------------------------------------ predictions (server only)
    split, y, subj = arrays["split"], arrays["y"], arrays["subject_id"]
    preds = {}
    for variant, seed in jobs:
        m = load(paths.checkpoints / f"graph_{variant}_s{seed}.pt", reg, cfg, len(H), dev)
        for hi, h in enumerate(H):
            idx = np.arange(len(y))
            preds[(f"graph_{variant}_s{seed}", h)] = torch.sigmoid(predict(m, data, hi, idx)).float().cpu().numpy()
    tr = split == "train"
    for h in H:
        X = arrays[f"tab_{h}"]
        gm, gname = gbm_model(cfg, y[tr], seeds[0], log)
        with Timer(log, f"{gname} {h}"):
            gm.fit(X[tr], y[tr])
        preds[("gbm", h)] = gm.predict_proba(X)[:, 1]
        with Timer(log, f"logreg {h}"):
            lr = logreg(cfg).fit(X[tr], y[tr])
        preds[("logreg", h)] = lr.predict_proba(X)[:, 1]
    np.savez_compressed(paths.processed / "predictions.npz",
                        **{f"{k}__{h}": v.astype(np.float32) for (k, h), v in preds.items()})

    # ------------------------------------------------------------------ aggregate metrics
    rows, cal = [], []
    nb, bseed = cfg["explain"]["bootstrap_n"], cfg["explain"]["bootstrap_seed"]
    for (name, h), p in preds.items():
        for s in SPLITS:
            idx = np.where(split == s)[0]
            if len(idx) < 50:
                continue
            r = boot_disc(y[idx], p[idx], subj[idx], nb, bseed)
            rows.append({"model": name, "horizon": h, "split": s, "n": len(idx), **r})
            if s == "test" and (name.endswith("main_s%d" % seeds[0]) or name in ("gbm", "logreg")):
                q = pd.qcut(pd.Series(p[idx]).rank(method="first"), 10, labels=False).to_numpy()
                for b in range(10):
                    k = q == b
                    cal.append({"model": name, "horizon": h, "decile": b + 1, "n": int(k.sum()),
                                "mean_pred": float(p[idx][k].mean()), "obs_rate": float(y[idx][k].mean())})
    out = paths.results / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "discrimination.csv", index=False)
    pd.DataFrame(cal).to_csv(out / "calibration_deciles.csv", index=False)
    main = df[df.model.str.startswith("graph_main")].groupby(["horizon", "split"])[["auroc", "auprc", "brier"]].agg(["mean", "std"])
    main.to_csv(out / "discrimination_graph_seed_summary.csv")
    log.info("discrimination (test):\n%s", df[df.split == "test"][["model", "horizon", "auroc", "auprc"]].round(3).to_string())


if __name__ == "__main__":
    main()
