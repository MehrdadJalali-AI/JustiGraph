"""Data container, training (removal-aware), temperature scaling and batched inference."""

from __future__ import annotations

import numpy as np
import torch

from justigraph.model import EvidenceGraphNet, bce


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


def train(data, reg, cfg, seed, variant, log):
    torch.manual_seed(seed)
    m = cfg["model"]
    H = len(data.h)
    model = build(reg, cfg, H, variant).to(data.dev)
    opt = torch.optim.AdamW(model.parameters(), lr=m["lr"], weight_decay=m["weight_decay"])
    tr = np.where(data.split == "train")[0]
    va = np.where(data.split == "val")[0]
    rows = np.array([(h, i) for h in range(H) for i in tr])
    pmax = 0.0 if variant == "no_removal_training" else m["evidence_dropout_max"]
    bs = cfg["compute"]["batch_size"]
    rng = np.random.default_rng(seed)
    best, best_state, bad = np.inf, None, 0
    for ep in range(m["max_epochs"]):
        model.train()
        rng.shuffle(rows)
        tot = []
        for s in range(0, len(rows), bs):
            r = rows[s:s + bs]
            hz = torch.as_tensor(r[:, 0], device=data.dev)
            idx = torch.as_tensor(r[:, 1], device=data.dev)
            c, d = data.cid[hz, idx], data.dt[hz, idx]
            mask = None
            if pmax > 0:
                p = torch.rand(len(r), 1, device=data.dev) * pmax
                mask = (torch.rand(c.shape, device=data.dev) >= p).float()
            loss = bce(model(c, d, hz, mask), data.y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot.append(loss.item())
        vl = np.mean([bce(predict(model, data, h, va), data.y[torch.as_tensor(va, device=data.dev)]).item()
                      for h in range(H)])
        log.info("[%s s%d] epoch %d train=%.4f val=%.4f", variant, seed, ep, np.mean(tot), vl)
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= m["patience"]:
                break
    model.load_state_dict(best_state)
    temperature(model, data, log)
    return model, float(best)


def temperature(model, data, log):
    ca = np.where(data.split == "calib")[0]
    if len(ca) == 0:
        return
    model.temp.fill_(1.0)
    L = torch.cat([predict(model, data, h, ca) for h in range(len(data.h))])
    Y = data.y[torch.as_tensor(ca, device=data.dev)].repeat(len(data.h))
    lt = torch.zeros(1, device=data.dev, requires_grad=True)
    opt = torch.optim.LBFGS([lt], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = bce(L / lt.exp(), Y)
        loss.backward()
        return loss

    opt.step(closure)
    model.temp.copy_(lt.detach().exp().clamp(0.25, 4.0))
    log.info("temperature %.3f", model.temp.item())


def load(path, reg, cfg, H, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build(reg, cfg, H, ck.get("variant", "main"))
    m.load_state_dict(ck["state"])
    return m.to(dev).eval()
