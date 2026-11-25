"""Masking: zero the forbidden actions and renormalise.

    z = p * 1[S] / P_S,      T = the k most likely allowed actions (all of S if |S| < k)
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .topk import topk_in_allowed


def masking(p: jax.Array, allowed: jax.Array, k: int):
    """p: (..., A) distribution, allowed: (..., A) bool. Returns (z, T)."""
    z = jnp.where(allowed, p, 0.0)
    z = z / z.sum(-1, keepdims=True)
    return z, topk_in_allowed(p, allowed, k)
