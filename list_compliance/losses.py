"""Rule losses on a batch of logits, for "no forbidden option anywhere in the top-k list".

logits (N, V) float, banned (N, V) bool, k int -> loss per row (N,). S = allowed options, F = banned ones.

  sl       semantic loss        -log P(S)                                       wants all forbidden MASS gone, never stops
  slt      tempered SL          the same on softmax(logits / T), T = 4          sees the low ranks better
  slk      top-k SL             -log of the allowed share within the raw top-k  list-aware, 0 when the list is clean
  casperL  CASPER-k-L           1/2 ||l - P(l)||^2, P = projection of the logits onto {every banned logit is at least
                                delta below the k-th best allowed one} (gamma = 1: the top-k allowed block moves together);
                                0 when the list is clean with margin delta. Same function as models/reg/casper_l_restoration.py
  hinge    plain logit hinge    1/2 sum_F relu(l_j - l_(k) + delta)^2           CASPER-k-L without the projection
  casper   CASPER-k             1/2 ||z - p||^2, z = exact projection of the probabilities (gamma = 0), the original method
"""
from __future__ import annotations

import torch

METHODS = ("none", "sl", "slt", "slk", "casperL", "hinge", "casper")
NEG = -1e9


def kth_allowed(logits, banned, k):
    """The k-th largest allowed logit (N, 1), or the smallest allowed one where fewer than k are allowed; and m = min(k, |S|)."""
    m = (~banned).sum(-1, keepdim=True).clamp(max=k)
    top = logits.masked_fill(banned, NEG).topk(k, -1).values
    return top.gather(-1, (m - 1).clamp(min=0)), m


def semantic_loss(logits, banned, k=None):
    return torch.logsumexp(logits, -1) - torch.logsumexp(logits.masked_fill(banned, NEG), -1)


def topk_semantic_loss(logits, banned, k):
    lk, _ = kth_allowed(logits, banned, k)
    raw_k = logits.topk(k, -1).values[:, -1:]
    inside = (~banned & (logits >= lk)) | (banned & (logits >= raw_k))   # the top-k allowed, plus the banned ones in the raw list
    return torch.logsumexp(logits.masked_fill(~inside, NEG), -1) - torch.logsumexp(logits.masked_fill(banned | (logits < lk), NEG), -1)


def casper_l(logits, banned, k, delta=2.0):
    lk, m = kth_allowed(logits, banned, k)
    m = m.to(logits.dtype)
    active = banned & (logits > lk - delta)
    for _ in range(200):                       # exact active set: starts too large, only shrinks
        n = active.sum(-1, keepdim=True)
        u = (m * lk + (logits * active).sum(-1, keepdim=True) + n * delta) / (m + n)
        new = active & (logits > (u - delta).detach())
        if torch.equal(new, active):
            break
        active = new
    return 0.5 * (m * (u - lk) ** 2 + (((logits - u + delta) ** 2) * active).sum(-1, keepdim=True))[:, 0]


def hinge(logits, banned, k, delta=2.0):
    lk, _ = kth_allowed(logits, banned, k)
    return 0.5 * (((logits - lk + delta).clamp(min=0) ** 2) * banned).sum(-1)


def casper(logits, banned, k, eps0=1e-3):
    """Rows need |S| >= k."""
    p = logits.softmax(-1)
    lk, _ = kth_allowed(logits, banned, k)
    T = ~banned & (logits >= lk)
    mT = p.masked_fill(~T, 2.0).amin(-1, keepdim=True)
    MT = p.masked_fill(T, -1.0).amax(-1, keepdim=True)
    eps = mT.detach().clamp(max=eps0)
    with torch.no_grad():
        lo, hi = mT.clone(), torch.maximum(MT + eps, mT)
        for _ in range(30):
            u = (lo + hi) / 2
            phi = ((u - p).clamp(min=0) * T).sum(-1, keepdim=True) - ((p - u + eps).clamp(min=0) * ~T).sum(-1, keepdim=True)
            lo, hi = torch.where(phi < 0, u, lo), torch.where(phi < 0, hi, u)
        u, on = (lo + hi) / 2, mT < MT + eps
        L, Hh = T & (p <= u) & on, ~T & (p >= u - eps) & on
    nH = Hh.sum(-1, keepdim=True)
    u = ((p * (L | Hh)).sum(-1, keepdim=True) + nH * eps) / (L.sum(-1, keepdim=True) + nH).clamp(min=1)
    z = torch.where(L, u, torch.where(Hh, u - eps, p))
    return 0.5 * ((z - p) ** 2).sum(-1)


def rule_loss(method, logits, banned, k, delta=2.0, temperature=4.0):
    logits = logits.float()
    if method == "sl":
        return semantic_loss(logits, banned)
    if method == "slt":
        return semantic_loss(logits / temperature, banned)
    if method == "slk":
        return topk_semantic_loss(logits, banned, k)
    if method == "casperL":
        return casper_l(logits, banned, k, delta)
    if method == "hinge":
        return hinge(logits, banned, k, delta)
    if method == "casper":
        return casper(logits, banned, k)
    raise ValueError(method)


def parse_method(name: str):
    """'casperL0.1' -> ('casperL', 0.1); 'none' -> ('none', 0.0)."""
    if name == "none":
        return "none", 0.0
    for m in sorted(METHODS, key=len, reverse=True):
        if name.startswith(m):
            return m, float(name[len(m):])
    raise ValueError(f"unknown method '{name}' (none, or sl/slt/slk/casperL/hinge/casper followed by the weight)")
