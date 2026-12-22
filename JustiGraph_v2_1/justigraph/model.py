"""Temporal evidence-graph network.

Each ED visit is a star graph: one visit node linked to its evidence nodes (feature x value bin;
node types demographic, triage, vital, complaint, prior disease, home medication, current lab,
history lab, ECG). Edge features are the node type, the horizon and a Time2Vec encoding of the hours
since the evidence became available. Message passing is multi-head attention over the visit's evidence
(evidence nodes also exchange messages, i.e. a fully connected evidence neighbourhood), and the visit
node's final state gives the ACS logit. One network serves all horizons (horizon embedding).

Explanations need to REMOVE evidence. Every attention layer therefore takes a per-node keep weight
m in [0, 1], added as log(m) to the attention logits of that node as a key. m = 0 removes the node
exactly (no other node can read from it), m = 1 keeps it, values in between give a differentiable
relaxation used by mask optimisation and integrated gradients. Training with random evidence removal
("removal-aware training") keeps removed-evidence inputs in distribution.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e4


class Time2Vec(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(1, 1)
        self.per = nn.Linear(1, d - 1)

    def forward(self, t):
        t = torch.log1p(t.clamp(min=0)).unsqueeze(-1)
        return torch.cat([self.lin(t), torch.sin(self.per(t))], -1)


class MaskedBlock(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.h, self.dk = h, d // h
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)
        self.last_attn = None

    def forward(self, x, key_bias, keep_attn=False, visit_only=False):
        """visit_only: compute the output of the visit node alone (enough in the last layer)."""
        B, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        if visit_only:
            q, x = q[:, :, :1], x[:, :1]
        s = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)
        s = s + key_bias[:, None, None, :]
        a = s.softmax(-1)
        if keep_attn:
            self.last_attn = a.detach()
        x = x + self.drop(self.out((self.drop(a) @ v).transpose(1, 2).reshape(B, x.shape[1], d)))
        return x + self.drop(self.ff(self.n2(x)))


class EvidenceGraphNet(nn.Module):
    def __init__(self, n_concepts, concept_type, n_horizons, cfg, use_time=True):
        super().__init__()
        m = cfg["model"]
        d = m["d_model"]
        self.register_buffer("concept_type", torch.as_tensor(concept_type, dtype=torch.long))
        self.emb = nn.Embedding(n_concepts, d, padding_idx=0)
        self.type_emb = nn.Embedding(int(self.concept_type.max().item()) + 1, d)
        self.hz_emb = nn.Embedding(n_horizons, d)
        self.t2v = Time2Vec(d)
        self.use_time = use_time
        self.visit = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.blocks = nn.ModuleList([MaskedBlock(d, m["n_heads"], m["dropout"]) for _ in range(m["n_layers"])])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(m["dropout"]), nn.Linear(d, 1))
        self.register_buffer("temp", torch.ones(1))

    def forward(self, cid, dt, hz, mask=None, keep_attn=False):
        """cid, dt: (B, L); hz: (B,); mask: (B, L) keep weights in [0, 1] (None = keep all). Returns logits (B,)."""
        x = self.emb(cid) + self.type_emb(self.concept_type[cid])
        if self.use_time:
            x = x + self.t2v(dt)
        x = x + self.hz_emb(hz)[:, None, :]
        x = torch.cat([self.visit.expand(len(cid), -1, -1) + self.hz_emb(hz)[:, None, :], x], 1)
        pad = cid == 0
        if mask is None:
            bias = torch.where(pad, torch.full_like(dt, NEG), torch.zeros_like(dt))
        else:
            gone = pad | (mask <= 1e-6)
            bias = torch.where(gone, torch.full_like(dt, NEG), torch.log(mask.clamp(min=1e-6)))
        bias = torch.cat([torch.zeros(len(cid), 1, device=cid.device, dtype=bias.dtype), bias], 1)
        for i, b in enumerate(self.blocks):
            x = b(x, bias, keep_attn, visit_only=(i == len(self.blocks) - 1))
        return self.head(self.norm(x[:, 0])).squeeze(-1) / self.temp

    def cls_attention(self):
        """Attention of the visit node to each evidence node in the last layer, averaged over heads."""
        a = self.blocks[-1].last_attn
        return a[:, :, 0, 1:].mean(1)


def bce(logit, y):
    return F.binary_cross_entropy_with_logits(logit, y)
