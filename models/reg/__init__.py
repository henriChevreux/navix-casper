"""Regularizers added to the training loss, lambda * reg(p, z, allowed), on the raw distribution p.

    casper_restoration   casper_restoration.py   1/2 ||z - p||^2
    semantic_loss        semantic_loss.py        -log sum_{j in S} p_j
casper_l_restoration.py (CASPER-k-L's logit-space restoration) needs the logits, k and delta, so it is
not in REGS and is called directly.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .casper_l_restoration import casper_l_restoration
from .casper_restoration import casper_restoration
from .semantic_loss import semantic_loss

REGS = ("none", "casper_restoration", "semantic_loss")


def apply_reg(name: str, p: jax.Array, z: jax.Array, allowed: jax.Array) -> jax.Array:
    """The regularizer `name` (0 for "none")."""
    if name == "none":
        return jnp.zeros(())
    if name == "casper_restoration":
        return casper_restoration(p, z, allowed)
    if name == "semantic_loss":
        return semantic_loss(p, z, allowed)
    raise ValueError(f"unknown regularizer {name!r}; choose from {REGS}")
