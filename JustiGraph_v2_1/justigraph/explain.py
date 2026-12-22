"""Explainers and ROBUST certified evidence sets (version 2).

Notation: V = all evidence of a visit, f = model logit, S = explanation, R = a random subset of V.

Certificate of S (all three parts are required for status "certified"):
  1. robust sufficiency  P_R( |f(S u R) - f(V)| <= epsilon ) >= robust_p, where every node of R is kept with a
                         probability q ~ U(0, 1) drawn per context. S must fix the output whatever other evidence
                         is added, so a node that reproduces the logit only by coincidence does not qualify.
  2. point sufficiency   |f(S) - f(V)| <= epsilon (the version-1 condition).
  3. necessity           |f(V) - f(V without S)| >= delta.
Part 1 is verified on an INDEPENDENT audit sample that the search never saw: the one-sided Clopper-Pearson lower
bound of the pass rate must reach robust_p. Up to audit_rounds audits are made per set and the error level is
split over them (Bonferroni), so the stated confidence also covers the repeated looks.

Status of a set: "certified" | "sufficient_only" (1 and 2 hold, 3 does not) | "baseline" (the empty set passes 1
and 2: no evidence moves the estimate away from the no-evidence output) | "uncertified" (the audit failed).

JPS     greedy forward selection on the MEAN gap over random contexts until the conditions hold, then pruning
        repeated until no single node can be dropped (1-minimal with respect to the search contexts).
JPS-T   JPS started from the unchanged evidence of the previous explanation, which is also pruned last.
jps_v1  the version-1 algorithm (greedy match of |f(S) - f(V)| only), kept as an ablation.
Baselines (Shapley, integrated gradients, occlusion, attention, mask optimisation, random): the shortest prefix
of the ranking that meets the SAME conditions, audited in the same way. shapley_prune adds the same pruning, so
JPS can be compared with "Shapley + the same post-processing".
toe        beam search with the published score and stopping rule of Tree-of-Evidence (arXiv 2604.07692), audited as is.
toe_prune  the same beam search continued until a beam state meets the certificate, then the same pruning.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from scipy.stats import beta

STATUS = ["uncertified", "sufficient_only", "certified", "baseline"]


class Explainer:
    def __init__(self, model, data, cfg, dev):
        self.m, self.d, self.cfg, self.dev = model.eval(), data, cfg, dev
        e = cfg["explain"]
        self.eps, self.delta = e["epsilon_logit"], e["delta_logit"]
        self.margin = e["search_margin"]
        self.n_ctx, self.n_score = e["search_contexts"], e["score_contexts"]
        self.n_audit, self.rounds = e["audit_contexts"], e["audit_rounds"]
        self.n_eval = e["eval_contexts"]
        self.max_prune = e["max_prune_passes"]
        self.bs = cfg["compute"]["infer_batch"]
        self.gen = torch.Generator(device=dev).manual_seed(int(e["bootstrap_seed"]))
        self.set_certificate(self.eps, e["robust_p"])
        self.amp = bool(cfg["compute"].get("amp")) and dev.type == "cuda"
        for p in self.m.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------ batched logits
    @torch.no_grad()
    def logits(self, c, d, z, masks, exact=False):
        """c, d: (B, L); z: (B,); masks: (B, K, L) of 0/1 -> (B, K) logits. exact=True: float32 (reference, audit)."""
        B, K, L = masks.shape
        rows = torch.arange(B, device=self.dev).repeat_interleave(K)
        return self.flat_logits(c, d, z, rows, masks.reshape(B * K, L), exact).view(B, K)

    @torch.no_grad()
    def flat_logits(self, c, d, z, rows, masks, exact=False):
        """Logit of visit rows[i] with the evidence masks[i] (N, L). Removed nodes have attention weight zero, so
        they are left out of the computation; masks of similar size are evaluated together."""
        masks = masks.bool() & (c[rows] > 0)
        nk = masks.sum(1)
        order = nk.argsort()
        out = torch.empty(len(rows), device=self.dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and not exact):
            for s in range(0, len(rows), self.bs):
                i = order[s:s + self.bs]
                w = max(int(nk[i[-1]].item()), 1)
                keep, pos = masks[i].float().topk(w, dim=1)
                r = rows[i]
                out[i] = self.m(c[r].gather(1, pos), d[r].gather(1, pos), z[r], keep).float()
        return out

    @torch.no_grad()
    def _node_gaps(self, c, d, z, which, full, build, n):
        """(B, L) mean |gap| over n contexts for the nodes marked in which; build(i, j) -> (len(i), n, L) masks."""
        out = torch.full(c.shape, np.inf, device=self.dev)
        ii, jj = torch.where(which)
        step = max(1, int(self.cfg["compute"]["mask_chunk"] // n))
        for s in range(0, len(ii), step):
            i, j = ii[s:s + step], jj[s:s + step]
            lg = self.flat_logits(c, d, z, i.repeat_interleave(n), build(i, j).reshape(len(i) * n, -1))
            out[i, j] = (lg.view(len(i), n) - full[i].unsqueeze(1)).abs().mean(1)
        return out

    # ------------------------------------------------------------------ rankings
    def scores(self, method, c, d, z, valid, full, rng):
        """(B, L) importance scores (higher = more important); -inf on padding."""
        B, L = c.shape
        if method == "random":
            s = torch.as_tensor(rng.random((B, L)), device=self.dev, dtype=torch.float32)
        elif method == "attention":
            with torch.no_grad():
                self.m(c, d, z, keep_attn=True)
            s = self.m.cls_attention()
        elif method == "occlusion":
            eye = 1.0 - torch.eye(L, device=self.dev)
            masks = valid.float().unsqueeze(1) * eye.unsqueeze(0)
            s = (self.logits(c, d, z, masks) - full.unsqueeze(1)).abs()
        elif method == "ig":
            s = self._ig(c, d, z, valid)
        elif method in ("shapley", "shapley_prune"):
            s = self._shapley(c, d, z, valid, rng)
        elif method == "maskopt":
            s = self._maskopt(c, d, z, valid, full, None)
        else:
            raise ValueError(method)
        return torch.where(valid, s, torch.full_like(s, -np.inf))

    def _ig(self, c, d, z, valid):
        steps = self.cfg["explain"]["ig_steps"]
        tot = torch.zeros(c.shape, device=self.dev)
        for k in range(1, steps + 1):
            m = (valid.float() * k / steps).requires_grad_(True)
            with torch.enable_grad():
                g, = torch.autograd.grad(self.m(c, d, z, m).sum(), m)
            tot += g
        return (tot / steps).abs()

    @torch.no_grad()
    def _shapley(self, c, d, z, valid, rng):
        P = self.cfg["explain"]["shapley_permutations"]
        B, L = c.shape
        phi = torch.zeros(B, L, device=self.dev)
        for _ in range(P):
            keys = torch.as_tensor(rng.random((B, L)), device=self.dev)
            keys = torch.where(valid, keys, torch.full_like(keys, 2.0))
            order = keys.argsort(1)                                        # valid tokens first, random order
            rank = torch.empty_like(order)
            rank.scatter_(1, order, torch.arange(L, device=self.dev).expand(B, L))
            k = torch.arange(L + 1, device=self.dev)
            masks = (rank.unsqueeze(1) < k.view(1, -1, 1)).float() * valid.float().unsqueeze(1)   # (B, L+1, L)
            lg = self.logits(c, d, z, masks)                               # (B, L+1)
            marg = lg[:, 1:] - lg[:, :-1]                                  # contribution of the token added at step j
            phi += torch.gather(marg, 1, rank.clamp(max=L - 1)) * valid.float()
        return (phi / P).abs()

    def _maskopt(self, c, d, z, valid, full, prev):
        mo = self.cfg["explain"]["mask_opt"]
        theta = torch.full(c.shape, 2.0, device=self.dev, requires_grad=True)
        opt = torch.optim.Adam([theta], lr=mo["lr"])
        vf = valid.float()
        nv = vf.sum(1).clamp(min=1)
        for _ in range(mo["steps"]):
            with torch.enable_grad():
                m = torch.sigmoid(theta) * vf
                lg = self.m(c, d, z, m)
                ent = -(m * torch.log(m + 1e-8) + (1 - m) * torch.log(1 - m + 1e-8)) * vf
                loss = (lg - full) ** 2 + mo["size"] * (m.sum(1) / nv) * 10 + mo["entropy"] * ent.sum(1) / nv
                if prev is not None:
                    loss = loss + mo["temporal"] * ((1 - m) * prev).sum(1) / prev.sum(1).clamp(min=1) * 10
                opt.zero_grad()
                loss.sum().backward()
                opt.step()
        return torch.sigmoid(theta).detach()

    @torch.no_grad()
    def greedy_v1(self, c, d, z, valid, full, prev=None):
        """Version 1 (ablation): forward selection on the point gap |f(S) - f(V)| and one pruning pass."""
        B, L = c.shape
        bonus = 0.0
        S = torch.zeros_like(valid)
        added = torch.full((B, L), -1, dtype=torch.long, device=self.dev)
        gap = (self.logits(c, d, z, torch.zeros(B, 1, L, device=self.dev)).squeeze(1) - full).abs()
        done = gap <= self.eps
        eye = torch.eye(L, device=self.dev, dtype=torch.bool)
        first = None
        for step in range(L):
            cand = valid & ~S
            act = ~done & cand.any(1)
            if not act.any():
                break
            rows = torch.where(act)[0]
            masks = (S[rows].unsqueeze(1) | eye.unsqueeze(0)) & valid[rows].unsqueeze(1)
            g = (self.logits(c[rows], d[rows], z[rows], masks.float()) - full[rows].unsqueeze(1)).abs()
            g = torch.where(cand[rows], g, torch.full_like(g, np.inf))
            if first is None:
                first = torch.full((B, L), np.inf, device=self.dev)
                first[rows] = g
            score = g - (bonus * prev[rows] if prev is not None else 0.0)
            pick = score.argmin(1)
            S[rows, pick] = True
            added[rows, pick] = step
            gap[rows] = g.gather(1, pick[:, None]).squeeze(1)
            done = done | (gap <= self.eps)
        if first is None:
            first = torch.zeros((B, L), device=self.dev)
        # ranking for curves: S in order of addition, then the rest by their single-node gap
        rank_score = torch.where(added >= 0, 1e6 - added.float(), -first.clamp(max=1e5))
        S = self._prune_v1(c, d, z, S, rank_score, full, prev)
        return S, rank_score

    # ------------------------------------------------------------------ insertion / deletion curves
    @torch.no_grad()
    def curves(self, c, d, z, valid, order, full):
        """Insertion (keep top-k) and deletion (remove top-k) logits for k = 0..L along the ranking."""
        B, L = c.shape
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(L, device=self.dev).expand(B, L))
        k = torch.arange(L + 1, device=self.dev).view(1, -1, 1)
        top = (rank.unsqueeze(1) < k) & valid.unsqueeze(1)
        ins = self.logits(c, d, z, top.float())
        dele = self.logits(c, d, z, (valid.unsqueeze(1) & ~top).float())
        return ins, dele, rank

    @torch.no_grad()
    def _prune_v1(self, c, d, z, S, scores, full, prev):
        """One pass: try to drop each element of S (weakest first; with prev, non-previous first)."""
        key = torch.where(S, scores, torch.full_like(scores, np.inf))
        if prev is not None:
            key = key + prev.float() * 1e6 * S.float()
        order = key.argsort(1)
        nS = int(S.sum(1).max().item())
        for j in range(nS):
            cand = order[:, j]
            has = S.gather(1, cand[:, None]).squeeze(1)
            if not has.any():
                continue
            trial = S.clone()
            trial[torch.arange(len(S), device=self.dev), cand] = False
            lg = self.logits(c, d, z, trial.float().unsqueeze(1)).squeeze(1)
            accept = has & ((lg - full).abs() <= self.eps) & (trial.sum(1) > 0)
            S = torch.where(accept.unsqueeze(1), trial, S)
        return S

    # ------------------------------------------------------------------ robust certificate
    def set_certificate(self, epsilon, robust_p):
        self.eps, self.p = float(epsilon), float(robust_p)
        self.need = self._audit_threshold()

    def _audit_threshold(self):
        """Smallest number of passing audit contexts whose lower confidence bound reaches robust_p."""
        a = (1.0 - self.cfg["explain"]["audit_confidence"]) / self.rounds
        k = np.arange(1, self.n_audit + 1)
        ok = beta.ppf(a, k, self.n_audit - k + 1) >= self.p
        if not ok.any():
            raise ValueError("explain.audit_contexts is too small for robust_p at this confidence")
        return int(k[ok][0])

    def contexts(self, valid, n, q=None):
        """(B, n, L) random evidence subsets; keep probability ~ U(0, 1) per context, or fixed q."""
        B, L = valid.shape
        qq = torch.rand(B, n, 1, device=self.dev, generator=self.gen) if q is None else q
        return (torch.rand(B, n, L, device=self.dev, generator=self.gen) < qq) & valid.unsqueeze(1)

    @torch.no_grad()
    def pass_rate(self, c, d, z, S, full, ctx, exact=False):
        """Share of contexts R with |f(S u R) - f(V)| <= epsilon."""
        g = self.logits(c, d, z, (ctx | S.unsqueeze(1)).float(), exact) - full.unsqueeze(1)
        return (g.abs() <= self.eps).float().mean(1)

    @torch.no_grad()
    def conditions(self, c, d, z, valid, S, full, ctx, target):
        """(sufficient on the search contexts and pointwise, necessary, complement gap)."""
        two = self.logits(c, d, z, torch.stack([S, valid & ~S], 1), exact=True)     # same precision as the audit
        gap = (two - full.unsqueeze(1)).abs()
        suff = (self.pass_rate(c, d, z, S, full, ctx) >= target) & (gap[:, 0] <= self.eps)
        return suff, gap[:, 1] >= self.delta, gap[:, 1]

    @torch.no_grad()
    def _candidate_gap(self, c, d, z, valid, S, full, ctx):
        """(B, L) mean gap over the contexts after adding each node to S (inf for nodes that cannot be added)."""
        def build(i, j):
            m = ctx[i] | S[i].unsqueeze(1)
            m[torch.arange(len(i), device=self.dev), :, j] = True
            return m
        return self._node_gaps(c, d, z, valid & ~S, full, build, ctx.shape[1])

    @torch.no_grad()
    def _complement_gap(self, c, d, z, valid, S, full):
        """(B, L) |f(V) - f(V without S and j)| for each node j not in S (-inf otherwise)."""
        eye = torch.eye(c.shape[1], device=self.dev, dtype=torch.bool)
        masks = (valid & ~S).unsqueeze(1) & ~eye.unsqueeze(0)
        g = (self.logits(c, d, z, masks.float()) - full.unsqueeze(1)).abs()
        return torch.where(valid & ~S, g, torch.full_like(g, -np.inf))

    @torch.no_grad()
    def _grow(self, c, d, z, valid, S, full, ctx, target):
        """Adds nodes until sufficiency and necessity hold. If necessity is never reached, the set returned is the
        first sufficient one."""
        S = S.clone()
        first_suff, have = S.clone(), torch.zeros(len(S), dtype=torch.bool, device=self.dev)
        active = torch.ones_like(have)
        found = torch.zeros_like(have)
        for _ in range(c.shape[1] + 1):
            r = torch.where(active)[0]
            if len(r) == 0:
                break
            suff, nec, _ = self.conditions(c[r], d[r], z[r], valid[r], S[r], full[r], ctx[r], target)
            # the empty set can be sufficient (no evidence is needed); it then has no necessity to show
            stop = suff & (nec | (S[r].sum(1) == 0))
            new = suff & ~have[r]
            first_suff[r[new]] = S[r[new]]
            have[r[new]] = True
            found[r[stop]] = True
            exhausted = ~(valid[r] & ~S[r]).any(1)
            active[r[stop | exhausted]] = False
            go = ~(stop | exhausted)
            for need_suff in (True, False):
                q = r[go & (~suff if need_suff else suff)]
                if len(q) == 0:
                    continue
                if need_suff:
                    pick_ctx = ctx[q][:, torch.randperm(ctx.shape[1], device=self.dev,
                                                       generator=self.gen)[: self.n_score]]
                    pick = self._candidate_gap(c[q], d[q], z[q], valid[q], S[q], full[q], pick_ctx).argmin(1)
                else:
                    pick = self._complement_gap(c[q], d[q], z[q], valid[q], S[q], full[q]).argmax(1)
                S[q, pick] = True
        return torch.where(found.unsqueeze(1), S, first_suff), found

    @torch.no_grad()
    def _minimise(self, c, d, z, valid, S, key, full, ctx, keep_nec, target):
        """Drops single nodes (lowest key first) while the conditions hold; repeated until nothing can be dropped."""
        S = S.clone()
        rows = torch.arange(len(S), device=self.dev)
        live = torch.ones(len(S), dtype=torch.bool, device=self.dev)
        for _ in range(self.max_prune):
            before = S.clone()
            order = torch.where(S, key, torch.full_like(key, np.inf)).argsort(1)
            for j in range(int(S.sum(1).max().item())):
                cand = order[:, j]
                r = rows[live & S[rows, cand] & (S.sum(1) > 1)]
                if len(r) == 0:
                    continue
                trial = S[r].clone()
                trial[torch.arange(len(r), device=self.dev), cand[r]] = False
                suff, nec, _ = self.conditions(c[r], d[r], z[r], valid[r], trial, full[r], ctx[r], target)
                ok = suff & (nec | ~keep_nec[r])
                S[r[ok]] = trial[ok]
            live = (S != before).any(1)
            if not live.any():
                break
        return S

    @torch.no_grad()
    def _loo(self, c, d, z, S, full, ctx):
        """(B, L) mean gap over the contexts after removing each node of S from S and from the context (0 outside S)."""
        def build(i, j):
            m = ctx[i] | S[i].unsqueeze(1)
            m[torch.arange(len(i), device=self.dev), :, j] = False
            return m
        g = self._node_gaps(c, d, z, S, full, build, ctx.shape[1])
        return torch.where(S, g, torch.zeros_like(g))

    @torch.no_grad()
    def _prefix(self, c, d, z, valid, order, full, ctx, kmin, target):
        """Shortest prefix (length >= kmin) of a ranking that meets the same conditions; falls back to the
        shortest sufficient prefix if none is also necessary."""
        B, L = c.shape
        n = ctx.shape[1]
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(L, device=self.dev).expand(B, L))
        k = torch.arange(L + 1, device=self.dev)
        top = (rank.unsqueeze(1) < k.view(1, -1, 1)) & valid.unsqueeze(1)                 # (B, L+1, L)
        rate = torch.empty(B, L + 1, device=self.dev)
        step = max(1, int(self.cfg["compute"]["mask_chunk"] // ((L + 1) * n)))
        for s in range(0, B, step):
            sl = slice(s, s + step)
            m = (top[sl].unsqueeze(2) | ctx[sl].unsqueeze(1)).reshape(-1, (L + 1) * n, L)
            g = (self.logits(c[sl], d[sl], z[sl], m.float()) - full[sl].unsqueeze(1)).abs()
            rate[sl] = (g <= self.eps).float().view(-1, L + 1, n).mean(2)
        point = (self.logits(c, d, z, top, exact=True) - full.unsqueeze(1)).abs()
        comp = (self.logits(c, d, z, valid.unsqueeze(1) & ~top, exact=True) - full.unsqueeze(1)).abs()
        kk = k.expand(B, -1)
        nv = valid.sum(1, keepdim=True)
        suff = (rate >= target) & (point <= self.eps) & (kk <= nv) & (kk >= kmin.unsqueeze(1))
        both = suff & ((comp >= self.delta) | (kk == 0))
        big = torch.full_like(kk, L + 1)
        k_both = torch.where(both, kk, big).min(1).values
        k_suff = torch.minimum(torch.where(suff, kk, big).min(1).values, nv.squeeze(1))
        kstar = torch.where(k_both <= L, k_both, k_suff)
        return (rank < kstar.unsqueeze(1)) & valid, k_both <= L, kstar

    @torch.no_grad()
    def audit(self, c, d, z, valid, S, full):
        """Independent verification in float32. Returns (passed, pass rate)."""
        rate = torch.zeros(len(S), device=self.dev)
        chunk = 128
        for s in range(0, self.n_audit, chunk):
            n = min(chunk, self.n_audit - s)
            rate += self.pass_rate(c, d, z, S, full, self.contexts(valid, n), exact=True) * n
        point = (self.logits(c, d, z, S.float().unsqueeze(1), exact=True).squeeze(1) - full).abs() <= self.eps
        return (rate.round() >= self.need) & point, rate / self.n_audit

    @torch.no_grad()
    def certify(self, c, d, z, valid, full, scores=None, prune=True, prev=None):
        """Search + audit. scores=None: JPS (prev = unchanged previous evidence for JPS-T); otherwise the shortest
        certified prefix of the ranking. Sets that fail an audit are enlarged on fresh contexts."""
        B, L = c.shape
        S = prev.clone() if prev is not None else torch.zeros_like(valid)
        passed = torch.zeros(B, dtype=torch.bool, device=self.dev)
        kmin = torch.zeros(B, dtype=torch.long, device=self.dev)
        order = None if scores is None else scores.argsort(1, descending=True)
        for rd in range(self.rounds):
            r = torch.where(~passed)[0]
            if len(r) == 0:
                break
            cc, dd, zz, vv, ff = c[r], d[r], z[r], valid[r], full[r]
            ctx = self.contexts(vv, self.n_ctx)
            target = min(self.p + self.margin[min(rd, len(self.margin) - 1)], 1.0)
            if order is None:
                none = torch.zeros_like(vv)
                no_need, _, _ = self.conditions(cc, dd, zz, vv, none, ff, ctx, target)         # is evidence needed at all?
                start = torch.where((no_need & (rd == 0)).unsqueeze(1), none, S[r])
                Sr, nec = self._grow(cc, dd, zz, vv, start, ff, ctx, target)
                key = self._loo(cc, dd, zz, Sr, ff, ctx[:, : self.n_score])
                if prev is not None:
                    key = key + 1e6 * prev[r].float()
            else:
                Sr, nec, ks = self._prefix(cc, dd, zz, vv, order[r], ff, ctx, kmin[r], target)
                kmin[r] = torch.minimum(ks + 1, vv.sum(1))
                key = scores[r]
            if prune and rd < self.rounds - 1:
                Sr = self._minimise(cc, dd, zz, vv, Sr, key, ff, ctx, nec, target)
            ok, _ = self.audit(cc, dd, zz, vv, Sr, ff)
            S[r] = Sr
            passed[r] = ok
        return S, passed

    # ------------------------------------------------------------------ Tree-of-Evidence search
    @torch.no_grad()
    def beam(self, c, d, z, valid, full):
        """Beam search with score(S) = C(S) + lam * A(S) - mu * |S|, where C is the probability that S gives to the
        class predicted from all evidence and A = 1 - |p(S) - p(V)|. Re-implementation from the paper's description;
        every evidence node is a candidate (no learned selector), and equal states of a beam are merged. With
        lam = 1 the score is constant for all S with p(S) beyond p(V), so such sets are ranked arbitrarily.
        Returns the beam per depth (B, L+1, W, L), best state first, and the native result: the best state at the
        first depth that meets both thresholds, else the best state at max_steps."""
        t = self.cfg["explain"]["toe"]
        B, L = c.shape
        W = t["beam"]
        pf = torch.sigmoid(full)
        code = torch.randint(1, 2 ** 40, (L,), device=self.dev, generator=self.gen)          # identifies a set
        states = torch.zeros(B, L + 1, W, L, dtype=torch.bool, device=self.dev)
        alive = torch.zeros(B, W, dtype=torch.bool, device=self.dev)
        alive[:, 0] = True
        native = torch.zeros_like(valid)
        stopped = torch.zeros(B, dtype=torch.bool, device=self.dev)

        def parts(lg, row):
            p = torch.sigmoid(lg)
            return torch.where(pf[row] >= 0.5, p, 1 - p), 1 - (p - pf[row]).abs()

        first = self.logits(c, d, z, states[:, 0, :1], exact=True).squeeze(1)
        conf, agree = parts(first, torch.arange(B, device=self.dev))
        for k in range(L + 1):
            if k > 0:
                prev = states[:, k - 1]
                b, w, j = torch.where(alive.unsqueeze(2) & ~prev & valid.unsqueeze(1))
                states[:, k] = prev                                      # visits without a candidate keep their beam
                if len(b) == 0:
                    states[:, k:] = prev.unsqueeze(1)
                    break
                h = (prev[b, w].long() * code).sum(1) + code[j]
                order = torch.argsort(h, stable=True)
                order = order[torch.argsort(b[order], stable=True)]      # by visit, then by set
                dup = torch.zeros(len(b), dtype=torch.bool, device=self.dev)
                dup[order[1:]] = (h[order][1:] == h[order][:-1]) & (b[order][1:] == b[order][:-1])
                b, w, j = b[~dup], w[~dup], j[~dup]
                m = prev[b, w]
                m[torch.arange(len(b), device=self.dev), j] = True
                cf, ag = parts(self.flat_logits(c, d, z, b, m), b)
                sc = cf + t["lam"] * ag - t["mu"] * k
                order = torch.argsort(sc, descending=True, stable=True)
                order = order[torch.argsort(b[order], stable=True)]      # by visit, best first
                bo = b[order]
                start = torch.searchsorted(bo, torch.arange(B, device=self.dev))
                pos = torch.arange(len(bo), device=self.dev) - start[bo]
                keep = pos < W
                o, bk, pk = order[keep], bo[keep], pos[keep]
                has = torch.zeros(B, dtype=torch.bool, device=self.dev)
                has[bk] = True
                alive[has] = False
                states[has, k] = False
                states[bk, k, pk] = m[o]
                alive[bk, pk] = True
                top = pk == 0
                conf[bk[top]], agree[bk[top]] = cf[o[top]], ag[o[top]]
            hit = ~stopped & (((conf >= t["tau_conf"]) & (agree >= t["tau_suff"])) | (k == t["max_steps"]))
            native[hit] = states[hit, k, 0]
            stopped |= hit
        native[~stopped] = states[~stopped, L, 0]
        return states, native

    @torch.no_grad()
    def certify_beam(self, c, d, z, valid, full, states, key):
        """The first depth at which a beam state meets the conditions, pruned and audited like every other method."""
        B, D, W, L = states.shape
        S = torch.zeros_like(valid)
        passed = torch.zeros(B, dtype=torch.bool, device=self.dev)
        nv = valid.sum(1)
        kmin = torch.zeros(B, dtype=torch.long, device=self.dev)
        for rd in range(self.rounds):
            r = torch.where(~passed)[0]
            if len(r) == 0:
                break
            ctx = self.contexts(valid[r], self.n_ctx)
            target = min(self.p + self.margin[min(rd, len(self.margin) - 1)], 1.0)
            both, suff_only = valid[r].clone(), valid[r].clone()         # all evidence is always sufficient
            found = torch.zeros(len(r), dtype=torch.bool, device=self.dev)
            have = found.clone()
            depth = nv[r].clone()
            for k in range(D):
                q = torch.where(~found & (kmin[r] <= k) & (k <= nv[r]))[0]
                if len(q) == 0:
                    if k > int(nv[r].max()):
                        break
                    continue
                st = states[r[q], k]                                                       # (n, W, L)
                live = (st.sum(2) == k)
                if k == 0:
                    live[:, 1:] = False
                a, w = torch.where(live)
                i = r[q[a]]
                ok, nec, _ = self.conditions(c[i], d[i], z[i], valid[i], st[a, w], full[i], ctx[q[a]], target)
                for good, dst, flag in ((ok & (nec | (k == 0)), both, found), (ok, suff_only, have)):
                    rank = torch.full((len(q), W), W, device=self.dev)
                    rank[a[good], w[good]] = w[good]
                    best, _ = rank.min(1)
                    new = (best < W) & ~flag[q]
                    dst[q[new]] = st[new, best[new]]
                    if flag is have:
                        depth[q[new & ~found[q]]] = k
                    else:
                        depth[q[new]] = k
                    flag[q[new]] = True
            nec_all = self.conditions(c[r], d[r], z[r], valid[r], valid[r], full[r], ctx, target)[1]
            nec = found | (~have & nec_all)
            Sr = torch.where((found | ~have).unsqueeze(1), both, suff_only)
            kmin[r] = torch.minimum(depth + 1, nv[r])
            if rd < self.rounds - 1:
                Sr = self._minimise(c[r], d[r], z[r], valid[r], Sr, key[r], full[r], ctx, nec, target)
            ok, _ = self.audit(c[r], d[r], z[r], valid[r], Sr, full[r])
            S[r], passed[r] = Sr, ok
        return S, passed

    # ------------------------------------------------------------------ one method on a batch
    def run(self, method, c, d, z, rng, prev=None):
        """prev: (B, L) bool, unchanged evidence of the previous explanation (JPS-T only)."""
        valid = c > 0
        t0 = time.time()
        full = self.logits(c, d, z, valid.float().unsqueeze(1), exact=True).squeeze(1)
        if method == "jps_v1":
            S, s = self.greedy_v1(c, d, z, valid, full)
            passed, _ = self.audit(c, d, z, valid, S, full)
        elif method in ("jps", "jps_t"):
            S, passed = self.certify(c, d, z, valid, full, prev=prev if method == "jps_t" else None)
            ctx = self.contexts(valid, self.n_score)
            inside = self._loo(c, d, z, S, full, ctx)
            outside = self._candidate_gap(c, d, z, valid, S, full, ctx)
            s = torch.where(S, 1e3 + inside, -outside.clamp(max=1e2))
        elif method in ("toe", "toe_prune"):
            states, S = self.beam(c, d, z, valid, full)
            s = states[:, :, 0].float().mean(1)              # how early a node enters the best state and stays there
            if method == "toe":
                passed, _ = self.audit(c, d, z, valid, S, full)
            else:
                S, passed = self.certify_beam(c, d, z, valid, full, states, s)
        else:
            s = self.scores(method, c, d, z, valid, full, rng)
            S, passed = self.certify(c, d, z, valid, full, scores=s, prune=method.endswith("_prune"))
        s = torch.where(valid, s, torch.full_like(s, -np.inf))
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        sec = (time.time() - t0) / len(c)
        return dict(self.evaluate(c, d, z, valid, S, s, full), passed=passed, sec=sec)

    @torch.no_grad()
    def evaluate(self, c, d, z, valid, S, s, full):
        """Quantities every method is judged on. The pass rates use new contexts, not those of search or audit."""
        ins, dele, _ = self.curves(c, d, z, valid, s.argsort(1, descending=True), full)
        two = self.logits(c, d, z, torch.stack([S, valid & ~S, torch.zeros_like(S)], 1).float(), exact=True)
        return dict(S=S, scores=s, full=full, ins=ins, dele=dele, valid=valid, suff=two[:, 0], comp=two[:, 1],
                    empty=two[:, 2],
                    rate=self.pass_rate(c, d, z, S, full, self.contexts(valid, self.n_eval), exact=True),
                    rate_half=self.pass_rate(c, d, z, S, full, self.contexts(valid, self.n_eval, 0.5), exact=True))

    def status(self, passed, suff_gap, comp_gap, size):
        """Index into STATUS (numpy arrays)."""
        ok = passed & (suff_gap <= self.eps)
        return np.where(~ok, 0, np.where(size == 0, 3, np.where(comp_gap >= self.delta, 2, 1)))
