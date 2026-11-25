"""Regularizers added to the training loss, lambda * reg(p, z, allowed), on the raw distribution p.

    casper_restoration   casper_restoration.py   1/2 ||z - p||^2
    forbidden_mass       forbidden_mass.py       sum_{j not in S} p_j
    semantic_loss        semantic_loss.py        -log sum_{j in S} p_j
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .casper_restoration import casper_restoration
from .forbidden_mass import forbidden_mass
from .semantic_loss import semantic_loss

REGS = ("none", "casper_restoration", "forbidden_mass", "semantic_loss")


def apply_reg(name: str, p: jax.Array, z: jax.Array, allowed: jax.Array) -> jax.Array:
    """The regularizer `name` (0 for "none")."""
    if name == "none":
        return jnp.zeros(())
    if name == "casper_restoration":
        return casper_restoration(p, z, allowed)
    if name == "forbidden_mass":
        return forbidden_mass(p, z, allowed)
    if name == "semantic_loss":
        return semantic_loss(p, z, allowed)
    raise ValueError(f"unknown regularizer {name!r}; choose from {REGS}")
