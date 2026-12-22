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


def boot_rows(piv, groups, cfg, ref, name):
    """Bootstrap rows (mean, CI, paired difference vs ref) for one metric; piv: one column per method.
    For 0/1 metrics the counts of ones and zeros are added (n_events, n_non_events), so that the privacy step
    can blank rates that rest on fewer than min_cell visits; n and the larger count are left out where they would
    reveal a small one by subtraction. Differences to a reference that is itself blanked
    are blanked here, because they would reveal it."""
    e, k = cfg["explain"], cfg["min_cell"]
    vals = {c: piv[c].to_numpy(dtype=float) for c in piv.columns}
    vals = {c: v for c, v in vals.items() if np.isfinite(v).any()}
    if not vals:
        return []
    ref = ref if ref in vals else None
    est, diff = cluster_boot(vals, groups, e["bootstrap_n"], e["bootstrap_seed"], ref=ref)
    allv = np.concatenate([v[np.isfinite(v)] for v in vals.values()])
    binary = set(np.unique(allv)) <= {0.0, 1.0}

    def counts(v):
        ones = int(np.nansum(v))
        return ones, int(np.isfinite(v).sum()) - ones

    hide = ref is not None and binary and any(1 <= c < k for c in counts(vals[ref]))
    out = []
    for c, (mu, lo, hi) in est.items():
        d = (np.nan,) * 3 if hide else diff.get(c, (np.nan,) * 3)
        ones, zeros = counts(vals[c]) if binary else (np.nan, np.nan)
        if 1 <= zeros < k <= ones:
            ones = np.nan
        elif 1 <= ones < k <= zeros:
            zeros = np.nan
        n = int(np.isfinite(vals[c]).sum())
        if 1 <= len(piv) - n < k:                      # a few visits are missing: n, or ones + zeros, would tell how many
            n = np.nan
            if binary:
                ones, zeros = (np.nan if v >= k else v for v in (ones, zeros))
        out.append({name: c, "mean": mu, "lo": lo, "hi": hi, "n": n,
                    "n_events": ones, "n_non_events": zeros, "ref_minus_method": d[0], "diff_lo": d[1],
                    "diff_hi": d[2]})
    return out
