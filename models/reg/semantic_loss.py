"""Semantic loss (Xu et al., 2018): minus the log-probability that the network satisfies the rule.

    SL(p) = -log P(a in S) = -log sum_{j in S} p_j

For a single categorical action the constraint "a in S" has one model per allowed action, so the
probability is the allowed mass P_S. Used with masking ("masking + semantic loss").

It aims where the penalty sum_{j not in S} p_j aims (SL = -log(1 - forbidden mass)), but its gradient
is the penalty's divided by P_S: strong while the network still favours a forbidden action, and
like the penalty (SL ~ forbidden mass) once P_S is close to 1. Like the penalty, it is positive
whenever a forbidden action has any probability, so it never switches off.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

MIN_PROB = 1e-8  # keeps the log finite when a state's allowed mass underflows to 0


def semantic_loss(p: jax.Array, z: jax.Array, allowed: jax.Array) -> jax.Array:
    """Batch mean of -log sum_{j in S} p_j. p: (..., A), allowed: (..., A) bool; `z` is unused."""
    allowed_mass = jnp.where(allowed, p, 0.0).sum(-1)
    return -jnp.log(jnp.maximum(allowed_mass, MIN_PROB)).mean()
