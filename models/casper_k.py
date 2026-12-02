"""CASPER-k: the minimal edit of p whose top-k actions are allowed.

CASPER-k returns an edited distribution z and a support T ⊆ S with top_k(z) = T. It is a
closed-form surrogate of the Euclidean projection (a line-by-line port of the project's `casper_k`):

  |S| >= k   T = the k most likely allowed actions. With m_T = min_T p (weakest member of T),
             M_T = max_{j not in T} p (strongest non-member) and e = min(eps, m_T):
               L = {t in T : p_t <= M_T + e}           members too close to the outside
               H = {j not in T : p_j >= m_T - e}       non-members too close to T
               u = (sum_{L u H} p + |H| e) / (|L| + |H|)
               z_L = u,  z_H = u - e,  every other entry unchanged.
             Then z_t >= z_j + e for every t in T and j not in T, so top_k(z) = T and the mass is
             preserved. If L is empty, p is already k-compliant and z = p.
  |S| <  k   face projection: the mass outside S is spread uniformly over S, and T = S.

gamma > 0 tilts the margins so that a gamma-fraction of the differences inside T is kept
(z_t >= z_j + e + gamma (p_t - m_T)): the entries of T are compressed towards m_T, separated as above,
and the offsets added back. gamma = 0 is CASPER-k as above; with gamma = 1 the differences among T are
kept exactly, so the policy inside T keeps the network's ranking instead of flattening. Used by
tasks/pgx/asterix (--casper-gamma).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .topk import topk_in_allowed


def casper_k(p: jax.Array, allowed: jax.Array, k: int, eps: float = 1e-3, gamma: float = 0.0):
    """p: (..., A) distribution, allowed: (..., A) bool. Returns (z, T)."""
    T = topk_in_allowed(p, allowed, k)
    big = allowed.sum(-1, keepdims=True) >= k
    z = jnp.where(big, _separate_topk(p, T, eps, gamma), _face_projection(p, allowed))
    return z, jnp.where(big, T, allowed)


def _separate_topk(p, T, eps, gamma):
    """Edit p so that every member of T beats every non-member by a margin e (case |S| >= k)."""
    tilt = jnp.where(T, gamma * (p - _min_in(p, T)), 0.0)
    y = p - tilt
    m_t, m_out = _min_in(y, T), _max_out(y, T)
    e = jnp.minimum(jax.lax.stop_gradient(m_t), eps)
    L = T & (y <= m_out + e)
    H = ~T & (y >= m_t - e)
    n_l, n_h = L.sum(-1, keepdims=True), H.sum(-1, keepdims=True)
    u = ((y * (L | H)).sum(-1, keepdims=True) + n_h * e) / jnp.maximum(n_l + n_h, 1)
    z = jnp.where(L, u, jnp.where(H, u - e, y))
    return jnp.where(n_l > 0, z, y) + tilt


def _face_projection(p, allowed):
    """Spread the forbidden mass uniformly over S (case |S| < k)."""
    forbidden = jnp.where(allowed, 0.0, p).sum(-1, keepdims=True)
    n_allowed = jnp.maximum(allowed.sum(-1, keepdims=True), 1)
    return jnp.where(allowed, p + forbidden / n_allowed, 0.0)


def _min_in(x, T):
    return jnp.where(T, x, 2.0).min(-1, keepdims=True)


def _max_out(x, T):
    return jnp.where(T, -1.0, x).max(-1, keepdims=True)
