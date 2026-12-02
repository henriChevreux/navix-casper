"""Models: shields on the policy's output distribution, for top-k sampling.

A model maps the raw distribution p = softmax(logits) and the allowed set S (bool mask) to an
output distribution z and a top-k support T. The agent samples from z restricted to T
(`topk_sampler`). The two constraining layers (masking, casper_k) guarantee T ⊆ S, so the agent
never executes a forbidden action; `none` is the unconstrained policy (no layer).

    none       (no layer)     z = p, T = the k most likely actions (S is ignored)
    masking    masking.py     z = p * 1[S] / P_S
    casper_k   casper_k.py    z = CASPER-k(p, S)

The regularizers added to the training loss are in models/reg/.

casper_k_l.py (CASPER-k-L, logit space) works on the logits, not on p, so it is not in MODELS: the
tasks that train with it call it directly (tasks/pgx/asterix). Its execution is masking's.
"""
from __future__ import annotations

import jax

from .casper_k import casper_k
from .casper_k_l import casper_k_l, project_logits
from .masking import masking
from .topk import topk_mask, topk_sampler

__all__ = ["LAYERS", "MODELS", "apply_model", "casper_k", "casper_k_l", "masking", "project_logits", "topk_mask",
           "topk_sampler"]

MODELS = ("none", "masking", "casper_k")
LAYERS = ("masking", "casper_k")  # the constraining layers


def apply_model(name: str, p: jax.Array, allowed: jax.Array, k: int, casper_eps: float = 1e-3,
                casper_gamma: float = 0.0):
    """Returns (z, T) for the model `name` (casper_gamma: CASPER-k's margin tilt, see casper_k.py)."""
    if name == "none":
        return p, topk_mask(p, k)
    if name == "masking":
        return masking(p, allowed, k)
    if name == "casper_k":
        return casper_k(p, allowed, k, casper_eps, casper_gamma)
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")
