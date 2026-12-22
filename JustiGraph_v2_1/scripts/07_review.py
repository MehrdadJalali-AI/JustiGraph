#!/usr/bin/env python
"""Manual check of the narrative detector, in the terminal ON THE SERVER (the claims are patient-derived text).

    python scripts/07_review.py            # judge the claims; stops with q, continues where you stopped
    bash run_justigraph.sh                 # afterwards: renews the report with E5_detector_review.csv

You see one claim, the evidence it cites and the full evidence list, not the detector's opinion. Two questions:
  d = the claim contradicts the listed evidence (wrong direction, or denies something that is present)
  m = the claim mentions a finding, test or diagnosis that is not in the evidence list
Answer with d, m, dm (both) or Enter (neither); b = back one claim, q = stop."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
from scipy.stats import beta  # noqa: E402

from justigraph.common import Paths, config_from_args, parser, read_json  # noqa: E402


def rate(k, n, min_cell):
    """Share with exact 95% interval. Small counts are not shown; the row then says on which side they are."""
    if n < min_cell:
        return dict(n_claims=n, share=None, lo=None, hi=None, note="")
    if 1 <= k < min_cell or 1 <= n - k < min_cell:
        side = f"fewer than {min_cell}" if k < min_cell else f"all but fewer than {min_cell}"
        return dict(n_claims=n, share=None, lo=None, hi=None, note=f"{side} of the claims")
    return dict(n_claims=n, share=k / n, lo=float(beta.ppf(.025, k, n - k + 1)) if k else 0.0,
                hi=float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.0, note="")


def summarise(claims, answers, min_cell):
    """Precision of each flag, errors missed among unflagged claims, errors left in final texts."""
    done = [(c, answers[str(i)]) for i, c in enumerate(claims) if str(i) in answers]
    out = []
    for flag, key, label in (("flag_direction", "d", "direction"), ("flag_mention", "m", "mention")):
        hit = [a for c, a in done if c["kind"] == "flagged" and c[flag]]
        out.append({"check": label, "quantity": "flagged claims that are real errors (precision)",
                    **rate(sum(key in a for a in hit), len(hit), min_cell)})
        for kind, q in (("passed", "errors among first-draft claims without any flag (missed)"),
                        ("final", "errors among final LLM-written claims")):
            sel = [a for c, a in done if c["kind"] == kind]
            out.append({"check": label, "quantity": q, **rate(sum(key in a for a in sel), len(sel), min_cell)})
    return pd.DataFrame(out)


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg)
    claims = read_json(paths.processed / "review_claims.json")
    f = paths.processed / "review_answers.json"
    ans = read_json(f) if f.exists() else {}
    i = 0
    while i < len(claims):
        if str(i) in ans:
            i += 1
            continue
        c = claims[i]
        print("\n" + "=" * 90 + f"\nClaim {i + 1} of {len(claims)}   (cites {', '.join(c['cited']) or 'nothing'})\n\n  {c['text']}\n")
        for x in c["evidence"]:
            print("  *" if x.split(":")[0] in c["cited"] else "   ", x)
        a = input("\n[d]irection wrong, [m]entions something not listed, dm = both, Enter = neither, b = back, q = stop: ").strip().lower()
        if a == "q":
            break
        if a == "b":
            i = max(i - 1, 0)
            ans.pop(str(i), None)
            continue
        if a not in ("", "d", "m", "dm", "md"):
            print("Not understood, please repeat.")
            continue
        ans[str(i)] = a
        f.write_text(json.dumps(ans))
        i += 1
    t = summarise(claims, ans, cfg["min_cell"])
    t.to_csv(paths.results / "tables" / "E5_detector_review.csv", index=False)
    print(f"\n{len(ans)} of {len(claims)} claims judged.\n" + t.to_string(index=False))


if __name__ == "__main__":
    main()
