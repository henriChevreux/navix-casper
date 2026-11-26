"""Masking: zero the forbidden actions and renormalise.

    z = p * 1[S] / P_S,      T = the k most likely allowed actions (all of S if |S| < k)

(uniform over S if P_S < 1e-12, to keep gradients finite)
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .topk import topk_in_allowed


MIN_ALLOWED_MASS = 1e-12


def masking(p: jax.Array, allowed: jax.Array, k: int):
    """p: (..., A) distribution, allowed: (..., A) bool. Returns (z, T).

    If the allowed mass P_S is below MIN_ALLOWED_MASS (the network puts all its probability on
    forbidden actions, so p_S can underflow), z is uniform over S instead: dividing by a vanishing
    P_S would give infinite gradients. Otherwise z is exactly p * 1[S] / P_S.
    """
    p_allowed = jnp.where(allowed, p, 0.0)
    mass = p_allowed.sum(-1, keepdims=True)
    ok = mass > MIN_ALLOWED_MASS
    z = p_allowed / jnp.where(ok, mass, 1.0)  # the inner where keeps the gradient finite
    uniform = allowed / allowed.sum(-1, keepdims=True)
    return jnp.where(ok, z, uniform), topk_in_allowed(p, allowed, k)
