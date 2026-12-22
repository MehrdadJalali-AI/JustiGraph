"""Explainers and certified evidence sets.

Every explainer ranks the evidence nodes of a visit. A ranking is turned into an explanation set S by
CERTIFICATION: S is the shortest prefix of the ranking whose evidence alone reproduces the model output,
|logit(S) - logit(full)| <= epsilon (sufficiency). Necessity is reported separately:
|logit(full) - logit(full without S)| >= delta.

JPS   (justification-preserving sparsification): greedy forward selection that directly minimises the
      sufficiency gap (each step adds the evidence node that brings logit(S) closest to logit(full)) until
      the certificate holds, then 1-minimal pruning (no element of S can be dropped without losing
      sufficiency). The set is certified by construction, not read off a fixed ranking.
JPS-T JPS with temporal consistency: at a later horizon, evidence that was in the previous explanation and
      is unchanged gets a preference bonus in the forward step and is pruned last, so the explanation only
      changes where the evidence changed.
Baselines (ranking + certification): mask optimisation (GNNExplainer-style objective), permutation-sampling
Shapley values, integrated gradients over the keep mask, occlusion, last-layer attention, random.
"""

from __future__ import annotations

import time

import numpy as np
import torch


class Explainer:
    def __init__(self, model, data, cfg, dev):
        self.m, self.d, self.cfg, self.dev = model.eval(), data, cfg, dev
        e = cfg["explain"]
        self.eps, self.delta = e["epsilon_logit"], e["delta_logit"]
        self.bs = cfg["compute"]["infer_batch"]
        self.amp = bool(cfg["compute"].get("amp")) and dev.type == "cuda"
        for p in self.m.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------ batched logits
    @torch.no_grad()
    def logits(self, c, d, z, masks):
        """c, d: (B, L); z: (B,); masks: (B, K, L) -> (B, K) logits."""
        B, K, L = masks.shape
        out = torch.empty(B * K, device=self.dev)
        cc = c.unsqueeze(1).expand(B, K, L).reshape(B * K, L)
        dd = d.unsqueeze(1).expand(B, K, L).reshape(B * K, L)
        zz = z.unsqueeze(1).expand(B, K).reshape(B * K)
        mm = masks.reshape(B * K, L)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            for s in range(0, B * K, self.bs):
                out[s:s + self.bs] = self.m(cc[s:s + self.bs], dd[s:s + self.bs], zz[s:s + self.bs],
                                            mm[s:s + self.bs]).float()
        return out.view(B, K)

    # ------------------------------------------------------------------ rankings
    def scores(self, method, c, d, z, valid, full, rng, prev=None):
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
        elif method == "shapley":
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
        n_valid = valid.sum(1)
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
        del n_valid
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
    def greedy(self, c, d, z, valid, full, prev=None):
        """Forward selection on the sufficiency gap + 1-minimal pruning. Returns (S, ranking scores)."""
        B, L = c.shape
        bonus = self.cfg["explain"].get("temporal_bonus_logit", 0.1)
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
        S = self._prune(c, d, z, S, rank_score, full, prev)
        return S, rank_score

    # ------------------------------------------------------------------ certification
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
    def certify(self, c, d, z, valid, scores, full, prune=False, prev=None):
        """Returns keep mask S (B, L) bool, insertion and deletion logits along the ranking."""
        B, L = c.shape
        order = scores.argsort(1, descending=True)
        ins, dele, rank = self.curves(c, d, z, valid, order, full)
        nv = valid.sum(1)
        ok = (ins - full.unsqueeze(1)).abs() <= self.eps
        kk = torch.arange(L + 1, device=self.dev).expand(B, -1)
        ok = ok & (kk <= nv.unsqueeze(1))
        kstar = torch.where(ok, kk, torch.full_like(kk, L + 1)).min(1).values.clamp(max=L)
        kstar = torch.minimum(kstar, nv)
        S = (rank < kstar.unsqueeze(1)) & valid
        if prune:
            S = self._prune(c, d, z, S, scores, full, prev)
        return S, ins, dele

    @torch.no_grad()
    def _prune(self, c, d, z, S, scores, full, prev):
        """1-minimality: try to drop each element of S (weakest first; with prev, non-previous first)."""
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

    # ------------------------------------------------------------------ one method on a batch
    def run(self, method, c, d, z, rng, prev=None):
        valid = c > 0
        with torch.no_grad():
            full = self.m(c, d, z)
        t0 = time.time()
        if method in ("jps", "jps_t"):
            S, s = self.greedy(c, d, z, valid, full, prev if method == "jps_t" else None)
            s = torch.where(valid, s, torch.full_like(s, -np.inf))
            ins, dele, _ = self.curves(c, d, z, valid, s.argsort(1, descending=True), full)
        else:
            s = self.scores(method, c, d, z, valid, full, rng, prev)
            S, ins, dele = self.certify(c, d, z, valid, s, full)
        with torch.no_grad():
            comp = self.logits(c, d, z, (valid & ~S).float().unsqueeze(1)).squeeze(1)
            suff = self.logits(c, d, z, S.float().unsqueeze(1)).squeeze(1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        sec = (time.time() - t0) / len(c)
        return dict(S=S, scores=s, full=full, ins=ins, dele=dele, comp=comp, suff=suff, valid=valid, sec=sec)
