"""Patient-level bootstrap and discrimination metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def disc(y, p):
    ok = 0 < y.sum() < len(y)
    return {"auroc": float(roc_auc_score(y, p)) if ok else np.nan,
            "auprc": float(average_precision_score(y, p)) if ok else np.nan,
            "brier": float(np.mean((p - y) ** 2)), "prevalence": float(y.mean())}


def boot_disc(y, p, groups, n_boot, seed):
    """Point estimate and 95% CI of AUROC / AUPRC / Brier with resampling of patients."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(inv))[:-1])
    est = disc(y, p)
    bs = {k: [] for k in ("auroc", "auprc", "brier")}
    for _ in range(n_boot):
        pick = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        r = disc(y[pick], p[pick])
        for k in bs:
            bs[k].append(r[k])
    out = dict(est)
    for k, v in bs.items():
        out[k + "_lo"], out[k + "_hi"] = float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))
    return out


def cluster_boot(values: dict, groups, n_boot, seed, ref=None):
    """Patient-level bootstrap of row means (NaN rows ignored). values: name -> (N,) array.
    Returns name -> (mean, lo, hi) and, if ref given, name -> (diff, lo, hi) vs ref."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(inv))[:-1])
    stats = {k: [] for k in values}
    diffs = {k: [] for k in values if ref is not None and k != ref}
    for _ in range(n_boot):
        pick = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        means = {k: np.nanmean(v[pick]) for k, v in values.items()}
        for k in stats:
            stats[k].append(means[k])
        for k in diffs:
            ok = np.isfinite(values[k][pick]) & np.isfinite(values[ref][pick])
            diffs[k].append(np.mean(values[ref][pick][ok] - values[k][pick][ok]) if ok.any() else np.nan)
    ci = lambda a: (float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5)))  # noqa: E731
    out = {k: (float(np.nanmean(v)),) + ci(np.array(stats[k])) for k, v in values.items()}
    dout = {}
    for k in diffs:
        ok = np.isfinite(values[k]) & np.isfinite(values[ref])
        dout[k] = (float(np.mean(values[ref][ok] - values[k][ok])),) + ci(np.array(diffs[k]))
    return out, dout


