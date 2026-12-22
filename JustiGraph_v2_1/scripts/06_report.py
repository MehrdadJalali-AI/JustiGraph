#!/usr/bin/env python
"""Step 06: quick-look figures, SUMMARY.md and the export zip (AGGREGATES ONLY, small-cell suppression and
an automatic privacy audit). Publication figures are made LOCALLY from the export with local/make_figures.py."""
import json
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from justigraph.common import PACKAGE_ROOT, Paths, config_from_args, parser, setup_logging  # noqa: E402
from justigraph.privacy import audit, merge_deciles, suppress_df, suppress_json  # noqa: E402


def md_table(df):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in df.astype(str).values])


def quicklook(res: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    f = res / "figdata" / "curves.csv"
    if f.exists():
        cur = pd.read_csv(f)
        for h, g in cur.groupby("horizon"):
            fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
            for m, gm in g.groupby("method"):
                ax[0].plot(gm["frac"], gm["ins_gap_mean"], label=m)
                ax[1].plot(gm["frac"], gm["del_path_mean"], label=m)
            ax[0].set_title(f"{h}: insertion |logit gap| (lower better)")
            ax[1].set_title(f"{h}: deletion toward the empty output (higher better)")
            ax[0].legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(out / f"quick_curves_{h}.png", dpi=120)
            plt.close(fig)


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("06_report", cfg, paths)
    k = cfg["min_cell"]
    quicklook(paths.results, paths.results / "quicklook")
    stamp = datetime.now().strftime("%Y%m%d")
    tag = "Temporal_" if cfg["project"]["run_tag"] == "temporal" else ""
    ex = paths.export / f"JustiGraph_v2_1_{tag}Results_{stamp}"
    if ex.exists():
        shutil.rmtree(ex)
    for f in paths.results.rglob("*"):
        if not f.is_file() or f.suffix not in (".csv", ".json", ".png"):
            continue
        dst = ex / f.relative_to(paths.results)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix == ".csv":
            df = pd.read_csv(f)
            if {"decile", "obs_rate"} <= set(df.columns):
                df = merge_deciles(df, k)
            suppress_df(df, k).to_csv(dst, index=False)
        elif f.suffix == ".json":
            dst.write_text(json.dumps(suppress_json(json.loads(f.read_text()), k), indent=2))
        else:
            shutil.copy2(f, dst)
    md = [f"# JustiGraph v2.1 results ({cfg['project']['run_tag']}, {datetime.now():%Y-%m-%d})", "",
          f"Aggregates only; cells and rates based on 1-{k - 1} visits are suppressed.", ""]
    for title, rel in (("Discrimination", "tables/discrimination.csv"), ("Choice of the certificate (select split)", "tables/E1_calibration.csv"),
                       ("E1 fidelity", "tables/E1_fidelity.csv"),
                       ("E1 at the size of the JPS-T set", "tables/E1_matched_size.csv"),
                       ("E2 temporal consistency", "tables/E2_temporal.csv"), ("E2 visits with T0 later than T1", "tables/E2_time_order.csv"),
                       ("E2 without visits with T0 later than T1", "tables/E2_temporal_ordered.csv"),
                       ("E3 stability", "tables/E3_stability.csv"),
                       ("E4 removal-aware training", "tables/E4_removal_training.csv"),
                       ("Direct paired comparisons (a - b)", "tables/E1_E2_direct.csv"),
                       ("E5 narratives", "tables/E5_narratives.csv"),
                       ("E5 version-2 and version-2.1 detector on the version-2 texts", "tables/E5_detectors_on_v2.csv"),
                       ("E5 manual check of the detector", "tables/E5_detector_review.csv")):
        if (ex / rel).exists():
            md += [f"## {title}", "", md_table(pd.read_csv(ex / rel)), ""]
    (ex / "SUMMARY.md").write_text("\n".join(md), encoding="utf-8")
    shutil.copy2(ex / "SUMMARY.md", paths.results / "SUMMARY.md")
    shutil.copy2(PACKAGE_ROOT / "configs" / "justigraph.yaml", ex / "justigraph.yaml")
    problems = audit(ex, k)
    (ex / "PRIVACY_AUDIT.txt").write_text(f"min_cell={k}\n" + ("PASSED\n" if not problems else
                                          "FAILED:\n" + "\n".join(problems) + "\n"))
    if problems:
        log.error("privacy audit FAILED -> no zip; see %s", ex / "PRIVACY_AUDIT.txt")
        raise SystemExit(1)
    z = paths.export / f"JustiGraph_v2_1_{tag}Results_{stamp}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in ex.rglob("*"):
            zf.write(f, f.relative_to(ex.parent))
    log.info("privacy audit passed; export: %s", z)


if __name__ == "__main__":
    main()
