"""Forbidden mass: the raw probability the network puts on forbidden actions.

    F(p) = sum_{j not in S} p_j

Used with masking ("masking + penalty"). It is positive whenever any forbidden action has
probability, so it never switches off.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


def forbidden_mass(p: jax.Array, z: jax.Array, allowed: jax.Array) -> jax.Array:
    """Batch mean of sum_{j not in S} p_j. p: (..., A), allowed: (..., A) bool; `z` is unused."""
    return jnp.where(allowed, 0.0, p).sum(-1).mean()
