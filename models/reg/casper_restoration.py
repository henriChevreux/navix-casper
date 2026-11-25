"""CASPER restoration: pull the raw distribution towards the model's output.

    R(p, z) = 1/2 ||z - p||^2          (CASPER's l2 penalty)

With z = CASPER-k(p, S), R is zero exactly when p already satisfies the rule with margin (z = p), so
it switches itself off once the network has learned the rule, and its gradient only touches the
entries CASPER-k edits.
"""
from __future__ import annotations

import jax


def casper_restoration(p: jax.Array, z: jax.Array, allowed: jax.Array) -> jax.Array:
    """Batch mean of 1/2 ||z - p||^2. p, z: (..., A); `allowed` is unused (uniform signature)."""
    return 0.5 * ((z - p) ** 2).sum(-1).mean()
