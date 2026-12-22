"""Data container, loading of the version-1 models and batched inference (version 2 trains nothing)."""

from __future__ import annotations

import numpy as np
import torch

from justigraph.model import EvidenceGraphNet


class Data:
    """All horizons of all stays as device tensors, padded to a common length."""

    def __init__(self, arrays: dict, horizons: list[str], dev):
        self.h = horizons
        L = max(arrays[f"cid_{h}"].shape[1] for h in horizons)
        pad = lambda a, v: np.pad(a, ((0, 0), (0, L - a.shape[1])), constant_values=v)  # noqa: E731
        self.cid = torch.as_tensor(np.stack([pad(arrays[f"cid_{h}"], 0) for h in horizons]), device=dev)
        self.fid = np.stack([pad(arrays[f"fid_{h}"], -1) for h in horizons])            # numpy (H, N, L)
        self.dt = torch.as_tensor(np.stack([pad(arrays[f"dt_{h}"], 0.0) for h in horizons]), device=dev)
        self.y = torch.as_tensor(arrays["y"], dtype=torch.float32, device=dev)
        self.split = arrays["split"]
        self.subject = arrays["subject_id"]
        self.dev = dev
        self.L = L

    def batch(self, hi, idx):
        idx_t = torch.as_tensor(idx, device=self.dev)
        hz = torch.full((len(idx),), hi, dtype=torch.long, device=self.dev)
        return self.cid[hi, idx_t], self.dt[hi, idx_t], hz

    def batch_trim(self, hi, idx):
        """Like batch, without the columns that are padding for every visit of the batch."""
        c, d, hz = self.batch(hi, idx)
        n = int((c > 0).any(0).nonzero().max().item()) + 1
        return c[:, :n], d[:, :n], hz


def build(reg, cfg, H, variant="main"):
    return EvidenceGraphNet(reg.n_concepts, reg.concept_type, H, cfg, use_time=(variant != "no_time"))


@torch.no_grad()
def predict(model, data, hi, idx, bs=8192, mask=None):
    model.eval()
    out = []
    for s in range(0, len(idx), bs):
        c, d, z = data.batch(hi, idx[s:s + bs])
        m = None if mask is None else mask[s:s + bs]
        out.append(model(c, d, z, m))
    return torch.cat(out) if out else torch.zeros(0, device=data.dev)


def load(path, reg, cfg, H, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build(reg, cfg, H, ck.get("variant", "main"))
    m.load_state_dict(ck["state"])
    return m.to(dev).eval()
