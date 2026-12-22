#!/usr/bin/env python
"""JustiGraph by sex, age and recorded race/ethnicity. Run where the MIMIC-IV data are stored.

No training, no GPU. Reads files of earlier runs (read-only) and writes ONE new CSV with aggregates:

    python subgroup_analysis.py --out JustiGraph_subgroups.csv

Block "performance": ACS counts, AUROC, mean predicted against observed risk, and the share of visits below the
"low risk" limit of 5% (among ACS visits: ACS that the model would call low risk), on the test and temporal test sets.
Block "explanations": set size and pass rate on the explained test visits (all ACS visits, sample of the others).
95% intervals: bootstrap of patients. The first check compares AUROC and Brier score with the published table.

Privacy (minimum cell 10): counts from 1 to 9 of visits, ACS or non-ACS visits, also below or above the limit, are
hidden with every value they could be computed from. If a hidden count could be found by subtraction from the total,
the next smallest group is hidden too. The finished file is read again and checked before it gets its final name.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

K = 10                                             # minimum cell
LOW = 0.05                                         # upper limit of the "low risk" category
HORIZONS = ["T0", "T1", "T3"]
SPLITS = ["test", "test_temporal"]
MODELS = ["graph_main_s11", "gbm"]
METHODS = ["jps_t", "jps", "shapley_prune"]
REFERENCE = {"sex": "Male", "age": "65-79", "race_ethnicity": "White"}
AGE = ["18-49", "50-64", "65-79", "80+"]
COUNTS = ["visits", "acs", "non_acs"]
CELLS = ["acs_low", "acs_not_low", "non_acs_low", "non_acs_not_low"]
SHARES = {"acs_low": "share_low_risk_among_acs", "non_acs_low": "share_low_risk_among_non_acs"}


# ------------------------------------------------------------------ groups
def ethnicity(value):
    s = str(value).upper().strip()
    if s.startswith("WHITE") or s == "PORTUGUESE":
        return "White"
    if s.startswith("BLACK"):
        return "Black"
    if s.startswith("HISPANIC") or s == "SOUTH AMERICAN":
        return "Hispanic or Latino"
    if s.startswith("ASIAN"):
        return "Asian"
    if s in ("", "NAN", "NONE", "<NA>") or any(w in s for w in ("UNKNOWN", "UNABLE", "DECLINED")):
        return "Not recorded"
    return "Other"


def groups(cohort):
    return {"sex": cohort["sex"].map({"M": "Male", "F": "Female"}).fillna("Not recorded").to_numpy(str),
            "age": np.array(AGE)[np.digitize(cohort["age"].to_numpy(float), [50, 65, 80])],
            "race_ethnicity": cohort["race"].map(ethnicity).to_numpy(str)}


# ------------------------------------------------------------------ small cells
def hide(cells, forced=()):
    """Groups to hide. cells: {group: [counts]}; the groups partition a total that is known.
    Hides every group with a count of 1..9, then further groups until no small count follows by subtraction."""
    hidden = {g for g, v in cells.items() if any(0 < x < K for x in v)} | set(forced)
    order = sorted(cells, key=lambda g: sum(cells[g]))
    while hidden and len(hidden) < len(cells):
        rest = np.sum([cells[g] for g in hidden], axis=0)
        if len(hidden) > 1 and not any(0 < x < K for x in rest):
            break
        hidden.add(next(g for g in order if g not in hidden))
    return hidden


# ------------------------------------------------------------------ statistics
class Boot:
    """Patient weights of the bootstrap samples, the same for all groups of a split."""

    def __init__(self, subject, n, seed):
        u, inv = np.unique(subject, return_inverse=True)
        rng = np.random.default_rng(seed)
        self.w = [np.ones(len(inv))]
        self.w += [np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv].astype(float) for _ in range(n)]

    def mean(self, x, m):
        """Weighted mean of x[m] in every sample; the first entry is the estimate."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.array([(w[m] * x[m]).sum() / w[m].sum() for w in self.w])

    def auroc(self, y, p, m):
        o = np.argsort(p[m], kind="stable")
        pos, ps = y[m][o] == 1, p[m][o]
        start = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])         # tied predictions share one step
        out = []
        for w in self.w:
            v = w[m][o]
            a, b = np.add.reduceat(v * pos, start), np.add.reduceat(v * ~pos, start)
            with np.errstate(invalid="ignore", divide="ignore"):
                out.append((a * (np.cumsum(b) - b / 2)).sum() / (a.sum() * b.sum()))
        return np.array(out)


class Table:
    def __init__(self):
        self.rows = []

    def add(self, key, measure, samples):
        """samples: number (a count) or array with the estimate first, then the bootstrap samples."""
        if np.ndim(samples) == 0:
            self.rows.append((*key, measure, str(int(samples)), "", ""))
        else:
            v = [samples[0], *np.nanpercentile(samples[1:], [2.5, 97.5])]
            self.rows.append((*key, measure, *(f"{x:.4f}" for x in v)))

    def hidden(self, key, measures):
        self.rows += [(*key, m, "hidden", "", "") for m in measures]

    def frame(self):
        return pd.DataFrame(self.rows, columns=["block", "split", "attribute", "group", "model", "horizon", "measure",
                                                "value", "lo", "hi"])


# ------------------------------------------------------------------ the two blocks
def performance(t, d, part, pred, boot):
    y, n = d["y"], len(d["y"])
    count = lambda m: [int(m.sum()), int((m & (y == 1)).sum()), int((m & (y == 0)).sum())]  # noqa: E731
    hidden_counts = {}
    for att, g in [("all", np.full(n, "All"))] + list(d["groups"].items()):
        masks = {x: g == x for x in np.unique(g)}
        cells = {x: count(m) for x, m in masks.items()}
        # fewer than 10 patients: treated like a small cell
        few = {x for x, m in masks.items() if len(np.unique(d["subject"][m])) < K}
        H = hidden_counts[att] = hide(cells, few)
        if att == "all" and H:
            raise SystemExit(f"split {part} is too small")
        for x in masks:
            key = ("performance", part, att, x, "", "")
            t.hidden(key, COUNTS) if x in H else [t.add(key, c, v) for c, v in zip(COUNTS, cells[x])]
        for (model, h), p in pred.items():
            low = p < LOW
            lc = {x: [int((m & (y == a) & (low == b)).sum()) for a in (1, 0) for b in (True, False)] for x, m in masks.items()}
            total_ok = not any(0 < int(v) < K for v in np.sum(list(lc.values()), axis=0))
            HL = hide(lc, H) if total_ok else set(masks)
            ref = REFERENCE.get(att)
            auc = {x: boot.auroc(y, p, m) for x, m in masks.items() if min(cells[x][1:]) >= K and x not in few}
            for x, m in masks.items():
                key = ("performance", part, att, x, model, h)
                if x in auc:
                    t.add(key, "auroc", auc[x])
                    if ref in auc and x != ref:
                        t.add(key, f"auroc_minus_{ref}", auc[x] - auc[ref])
                else:
                    t.hidden(key, ["auroc"])
                if x in H:
                    t.hidden(key, ["mean_predicted", "observed", "observed_to_predicted"])
                else:
                    a, b = boot.mean(p, m), boot.mean(y, m)
                    t.add(key, "mean_predicted", a)
                    t.add(key, "observed", b)
                    t.add(key, "observed_to_predicted", b / a)
                if x in HL:
                    t.hidden(key, CELLS + list(SHARES.values()))
                    continue
                for c, v in zip(CELLS, lc[x]):
                    t.add(key, c, v)
                for a, name in ((1, SHARES["acs_low"]), (0, SHARES["non_acs_low"])):
                    if (m & (y == a)).any():
                        t.add(key, name, boot.mean(low.astype(float), m & (y == a)))
    return hidden_counts


def explanations(t, d, rows, hidden_counts, boot):
    """d: the whole test set; rows: explained visits with their position in it (column at)."""
    n, y = len(d["y"]), d["y"]
    shown = np.zeros(n, bool)
    shown[rows["at"].unique()] = True
    for att, g in [("all", np.full(n, "All"))] + list(d["groups"].items()):
        masks = {x: g == x for x in np.unique(g)}
        cells = {x: [int((m & (y == a) & (shown == s)).sum()) for a in (1, 0) for s in (True, False)] for x, m in masks.items()}
        H = hide(cells, hidden_counts[att])
        for x, m in masks.items():
            key = ("explanations", "test", att, x, "", "")
            names = ["explained_acs", "explained_non_acs"]
            t.hidden(key, names) if x in H else [t.add(key, c, v) for c, v in zip(names, (cells[x][0], cells[x][2]))]
        for (h, method), r in rows.groupby(["horizon", "method"]):
            for x, m in masks.items():
                key = ("explanations", "test", att, x, method, h)
                if x in H:
                    t.hidden(key, ["set_size", "pass_rate"])
                    continue
                for col, name in (("size", "set_size"), ("robust_rate", "pass_rate")):
                    v = np.full(n, np.nan)
                    v[r["at"].to_numpy()] = r[col].to_numpy(float)
                    t.add(key, name, boot.mean(np.nan_to_num(v), m & np.isfinite(v)))


# ------------------------------------------------------------------ check of the finished file
def audit(f):
    """Independent of the code above: works only on the text of the file."""
    counts = set(COUNTS + CELLS + ["explained_acs", "explained_non_acs"])
    c = f[f["measure"].isin(counts)]
    v = pd.to_numeric(c["value"].where(c["value"] != "hidden"))
    bad = [f"small count: {tuple(x)}" for x in c.loc[(v > 0) & (v < K), ["split", "group", "measure"]].to_numpy()]
    keys = ["block", "split", "model", "horizon", "measure"]
    total = {tuple(r[keys]): r["value"] for _, r in c[c["attribute"] == "all"].iterrows()}
    for key, g in c[c["attribute"] != "all"].groupby(keys + ["attribute"]):
        top, h = total[key[:5]], g["value"] == "hidden"
        if top == "hidden":
            if not h.all():
                bad.append(f"groups shown under a hidden total: {key}")
            continue
        rest = int(top) - pd.to_numeric(g.loc[~h, "value"]).sum()
        if (not h.any() and rest != 0) or h.sum() == 1 or 0 < rest < K:
            bad.append(f"total and groups: {key}")
    # a share or an observed risk must not stand next to a hidden count
    at = ["block", "split", "attribute", "group"]
    lookup = {tuple(r[at + ["model", "horizon", "measure"]]): r["value"] for _, r in f.iterrows()}
    for k, val in lookup.items():
        need = {"observed": (*k[:4], "", "", "acs"), "observed_to_predicted": (*k[:4], "", "", "acs"),
                SHARES["acs_low"]: (*k[:6], "acs_low"), SHARES["non_acs_low"]: (*k[:6], "non_acs_low")}.get(k[6])
        if need and val != "hidden" and lookup[need] == "hidden":
            bad.append(f"rate next to a hidden count: {k}")
    return bad


def compare(pred, d, part, table):
    """The saved predictions must reproduce the published discrimination table."""
    for (model, h), p in pred.items():
        r = table[(table["model"] == model) & (table["horizon"] == h) & (table["split"] == part)]
        if len(r) != 1:
            raise SystemExit(f"no published value for {model} {h} {part}")
        m = np.ones(len(p), bool)
        one = Boot(d["subject"], 0, 0)
        for name, v in (("auroc", one.auroc(d["y"], p, m)[0]), ("brier", np.mean((p - d["y"]) ** 2))):
            if abs(v - r[name].iloc[0]) > 1e-4:
                raise SystemExit(f"{model} {h} {part}: {name} {v:.5f} here, {r[name].iloc[0]:.5f} published")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="~/justigraph")
    ap.add_argument("--out", default="JustiGraph_subgroups.csv")
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    root, out = Path(a.root).expanduser(), Path(a.out).expanduser()
    if out.exists():
        raise SystemExit(f"{out} exists already; choose another --out")
    v1 = root / "JustiGraph/outputs"
    files = {"visits": v1 / "processed/main/encoded.npz", "predictions": v1 / "processed/main/predictions.npz",
             "published": v1 / "results/main/tables/discrimination.csv",
             "cohort": root / "data/processed/main/cohort_final.parquet",
             "explanations": root / "JustiGraph_v2/outputs/processed/main/explain_rows.parquet"}
    for name, f in files.items():
        if not f.exists():
            raise SystemExit(f"missing file ({name}): {f}")

    with np.load(files["visits"], allow_pickle=False) as z:
        stay, subject, split, y = z["stay_id"], z["subject_id"], z["split"].astype(str), z["y"].astype(float)
    with np.load(files["predictions"], allow_pickle=False) as z:
        pred = {(m, h): z[f"{m}__{h}"].astype(float) for m in MODELS for h in HORIZONS}
    cohort = pd.read_parquet(files["cohort"])
    if "race" not in cohort:                        # not in the cohort file: take it from the ED table
        ed = pd.read_csv(root / "data/raw/mimic-iv-ed/ed/edstays.csv.gz", usecols=["stay_id", "race"])
        cohort = cohort.merge(ed, on="stay_id", how="left", validate="one_to_one")
    cohort = cohort.set_index("stay_id", verify_integrity=True).reindex(stay)
    if cohort["age"].isna().any() or not np.array_equal(cohort["label_acs"].astype(float), y) \
            or not np.array_equal(cohort["subject_id"], subject):
        raise SystemExit("cohort file and model input do not describe the same visits")
    att = groups(cohort)
    published = pd.read_csv(files["published"])
    explained = pd.read_parquet(files["explanations"])
    explained = explained[explained["method"].isin(METHODS)]

    t = Table()
    for part in SPLITS:
        idx = np.flatnonzero(split == part)
        d = {"y": y[idx], "subject": subject[idx], "groups": {k: v[idx] for k, v in att.items()}}
        p = {k: v[idx] for k, v in pred.items()}
        compare(p, d, part, published)
        print(f"{part}: {len(idx)} visits, saved predictions match the published table", flush=True)
        boot = Boot(d["subject"], a.bootstrap, 2026)
        H = performance(t, d, part, p, boot)
        if part == "test":
            at = pd.Series(np.arange(len(idx)), index=idx)
            rows = explained.assign(at=explained["stay"].map(at))
            if rows["at"].isna().any() or rows.duplicated(["horizon", "method", "stay"]).any():
                raise SystemExit("explained visits do not fit the test set")
            explanations(t, d, rows.assign(at=rows["at"].astype(int)), H, boot)

    tmp = out.with_name(out.name + ".unchecked")
    t.frame().to_csv(tmp, index=False)
    f = pd.read_csv(tmp, dtype=str, keep_default_na=False)
    bad = audit(f)
    if bad:
        tmp.unlink()
        raise SystemExit("PRIVACY CHECK FAILED, nothing written:\n" + "\n".join(bad[:20]))
    os.rename(tmp, out)
    print(f"privacy check passed; {len(f)} rows, {(f['value'] == 'hidden').sum()} hidden\nwritten: {out.resolve()}")


if __name__ == "__main__":
    main()
