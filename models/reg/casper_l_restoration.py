"""CASPER-k-L restoration: the logit-space distance to the CASPER-k-L region.

    R(l) = 1/2 ||P(l) - l||^2,   l = log_softmax(logits),   P = models/casper_k_l.project_logits

Zero exactly when every forbidden logit is delta below the weakest of the top-k allowed ones (and on
every step where nothing is forbidden); it lowers the violating forbidden logits and raises the anchor
(the k-th allowed logit). Measured on logits, it does not fade as probabilities get small and is not
satisfied by a flat output, unlike the probability-space casper_restoration. Needs the logits, k and
delta, so it is called directly (it is not in REGS).
"""
from __future__ import annotations

import jax

from ..casper_k_l import project_logits


def casper_l_restoration(logits: jax.Array, allowed: jax.Array, k: int, delta: float = 2.0) -> jax.Array:
    """Batch mean of 1/2 ||P(l) - l||^2."""
    l = jax.nn.log_softmax(logits, axis=-1)
    lp, _ = project_logits(l, allowed, k, delta)
    return 0.5 * ((lp - l) ** 2).sum(-1).mean()
