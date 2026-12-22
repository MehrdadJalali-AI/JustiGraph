"""Tests on models whose true justification is known.   python tests/test_certificate.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from justigraph import narrative as N
from justigraph.common import load_config
from justigraph.explain import Explainer


class Additive(torch.nn.Module):
    """logit = sum of the weights of the kept nodes; concept id i has weight w[i]."""

    def __init__(self, w):
        super().__init__()
        self.w = torch.tensor([0.0] + w)

    def forward(self, c, d, z, mask=None):
        keep = (c > 0).float() * (1.0 if mask is None else mask)
        return (self.w[c] * keep).sum(1)


def explainer(w, **kw):
    cfg = load_config()
    cfg["explain"].update(kw)
    ex = Explainer(Additive(w), None, cfg, torch.device("cpu"))
    c = torch.arange(1, len(w) + 1).unsqueeze(0)
    return ex, c, torch.zeros(1, len(w)), torch.zeros(1, dtype=torch.long)


def explain(ex, c, d, z, method, prev=None):
    r = ex.run(method, c, d, z, np.random.default_rng(0), prev)
    ids = {int(i) for i in c[0][r["S"][0]]}
    st = ex.status(r["passed"].numpy(), (r["suff"] - r["full"]).abs().numpy(), (r["comp"] - r["full"]).abs().numpy(),
                   r["S"].sum(1).numpy())
    return ids, int(st[0]), r


# nodes 1-4 (+2, +2, -2, -1) really drive the logit of 1.0; node 5 alone also gives 1.0, cancelled by node 6
W = [2.0, 2.0, -2.0, -1.0, 1.0, -1.0] + [0.01] * 10


def test_v1_accepts_a_coincidence_and_v2_does_not():
    ex, c, d, z = explainer(W)
    s1, st1, r1 = explain(ex, c, d, z, "jps_v1")
    assert s1 == {5} and st1 == 0 and r1["rate"][0] < 0.5            # one node, right logit, fails the audit
    for m in ("jps", "shapley", "shapley_prune", "occlusion"):
        s2, st2, r2 = explain(ex, c, d, z, m)
        assert s2 >= {1, 2, 3, 4, 5, 6} and st2 == 2 and r2["rate"][0] >= 0.9, (m, s2, st2)
    assert explain(ex, c, d, z, "jps")[0] == {1, 2, 3, 4, 5, 6}      # and nothing superfluous


def test_no_evidence_needed():
    ex, c, d, z = explainer([0.01] * 8)
    for m in ("jps", "jps_t", "shapley"):
        prev = torch.ones(1, 8, dtype=torch.bool) if m == "jps_t" else None
        s, st, _ = explain(ex, c, d, z, m, prev)
        assert s == set() and st == 3, (m, s, st)


def test_not_necessary_is_reported():
    ex, c, d, z = explainer([0.3, 0.02, 0.02])                       # evidence matters, but by less than delta
    s, st, _ = explain(ex, c, d, z, "jps")
    assert s == {1} and st == 1


def test_temporal_start_keeps_old_evidence():
    """Two interchangeable nodes: JPS-T keeps the one of the previous explanation."""

    class Either(torch.nn.Module):
        def forward(self, c, d, z, mask=None):
            k = (c > 0).float() * (1.0 if mask is None else mask)
            return 2.0 * torch.maximum((k * (c == 1)).amax(1), (k * (c == 2)).amax(1))

    for old in (0, 1):
        ex, c, d, z = explainer([0.0] * 6, delta_logit=0.0)
        ex.m = Either()
        prev = torch.zeros(1, 6, dtype=torch.bool)
        prev[0, old] = True
        assert explain(ex, c, d, z, "jps_t", prev)[0] == {old + 1}


def test_audit_threshold_is_conservative():
    """A set whose true pass rate equals robust_p must pass the audit rarely (at most the error level)."""
    ex, *_ = explainer(W)
    x = np.random.default_rng(1).binomial(ex.n_audit, ex.p, 200000)
    assert (x >= ex.need).mean() <= 0.05 / ex.rounds + 0.002


def test_citations():
    shown, items = {"E1": ("age", None), "E2": ("acuity", None)}, [("E1", "age: 70"), ("E2", "acuity: 2")]
    assert N.norm_ids(["[E1]", "e2: acuity", "age"]) == ["E1", "E2", "age"]
    _, cl = N.parse('{"claims": [{"text": "a", "evidence_ids": ["E1", "E9"]}, {"text": "b", "evidence_ids": []}]}')
    assert len(N.citation_errors(cl, shown)) == 2
    fixed, tmpl = N.repair(cl, shown, items)
    assert fixed == [{"text": "a", "evidence_ids": ["E1"]}] and not tmpl and not N.citation_errors(fixed, shown)
    fixed, tmpl = N.repair(None, shown, items)
    assert tmpl and not N.citation_errors(fixed, shown)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
