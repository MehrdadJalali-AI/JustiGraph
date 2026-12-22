"""Tests on models whose true justification is known.   python tests/test_certificate.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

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
    cfg["explain"].update({"epsilon_logit": 0.25, "robust_p": 0.9, **kw})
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


def test_beam_search():
    """Exhaustive check of the native Tree-of-Evidence result on a small additive model (beam wide enough = exact)."""
    import itertools
    w = [1.5, -0.7, 0.9, 0.4, -1.1, 0.2]
    ex, c, d, z = explainer(w)
    ex.cfg["explain"]["toe"] = dict(beam=64, max_steps=3, lam=1.0, mu=0.05, tau_conf=2.0, tau_suff=2.0)  # never stops early
    valid = c > 0
    full = ex.logits(c, d, z, valid.unsqueeze(1)).squeeze(1)
    states, native = ex.beam(c, d, z, valid, full)
    sig = lambda x: 1 / (1 + np.exp(-x))
    pf = sig(sum(w))

    def score(s):
        p = sig(sum(w[i] for i in s))
        return (p if pf >= 0.5 else 1 - p) + 1 - abs(p - pf)
    best = max(itertools.combinations(range(6), 3), key=score)
    got = torch.where(native[0])[0].tolist()                         # with lam = 1 every set with p(S) >= p(all) ties
    assert len(got) == 3 and abs(score(got) - score(best)) < 1e-5
    for k in range(4):                                               # all states of a depth differ and have k nodes
        got = [tuple(x) for x in states[0, k].int().tolist() if sum(x) == k]
        assert len(set(got)) == len(list(itertools.combinations(range(6), k)))


def test_beam_with_certificate():
    ex, c, d, z = explainer(W)
    s, st, r = explain(ex, c, d, z, "toe_prune")
    assert s == {1, 2, 3, 4, 5, 6} and st == 2 and r["rate"][0] >= 0.9
    ex, c, d, z = explainer([0.01] * 8)
    assert explain(ex, c, d, z, "toe_prune")[:2] == (set(), 3)
    ex, c, d, z = explainer([0.3, 0.02, 0.02])
    assert explain(ex, c, d, z, "toe_prune")[:2] == ({1}, 1)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
