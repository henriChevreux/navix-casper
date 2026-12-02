"""CASPER-k-L: CASPER-k in logit space (gamma = 1), a port of the project's `logit_casper.py`.

Only the forbidden actions are constrained, and the margin is on logits (a probability ratio):

    R_delta(S) = { l : min_{t in T} l_t >= l_j + delta for every forbidden j },
    T = the m = min(k, |S|) largest allowed logits, m_T = min_T l.

Projection P(l) (gamma = 1): the whole block T is lifted by a common Delta >= 0 and every violating
forbidden logit is lowered to (m_T + Delta) - delta (two-sided water-filling with T compressed to m_T):

    H = { forbidden j : l_j > u - delta },   u = (m m_T + sum_H l_j + |H| delta) / (m + |H|),
    Delta = u - m_T,   P(l)_T = l_T + Delta,   P(l)_H = u - delta,   every other entry unchanged.

H is found exactly by a fixed point (start from the over-approximation l_j > m_T - delta and shrink;
at most A iterations).

Properties:
  * Guarantee: top_k(P(l)) = T ⊆ S (if |S| < k, T = S and every forbidden logit is delta below them).
  * Execution = masking: T is shifted by a common amount, so softmax(P(l)) restricted to T is masking's
    distribution (same actions, same probabilities). On steps where nothing is forbidden, P(l) = l.
  * Restoration 1/2 ||P(l) - l||^2 (models/reg/casper_l_restoration.py) is zero exactly when every
    forbidden logit is delta below the weakest top-k allowed one, and is not small for a flat output
    (it then misses the margin by delta), unlike probability-space restoration.
The layer works on log-probabilities (log_softmax of the logits); P is shift-equivariant, so this is
the same as projecting the logits.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .topk import topk_mask


def project_logits(l: jax.Array, allowed: jax.Array, k: int, delta: float = 2.0):
    """P(l) and T. l: (..., A) logits, allowed: (..., A) bool with at least one allowed action."""
    A = l.shape[-1]
    T = topk_mask(jnp.where(allowed, l, -1e30), k) & allowed  # the m largest allowed logits
    m = T.sum(-1, keepdims=True).astype(l.dtype)
    m_t = jnp.where(T, l, jnp.inf).min(-1, keepdims=True)  # the weakest member (the anchor; gets gradient)
    forbidden = ~allowed

    def level(H):
        n_h = H.sum(-1, keepdims=True)
        return (m * m_t + jnp.where(H, l, 0.0).sum(-1, keepdims=True) + n_h * delta) / (m + n_h)

    H = forbidden & (l > m_t - delta)  # over-approximation
    for _ in range(A):  # exact active set: shrink until self-consistent
        H = forbidden & (l > jax.lax.stop_gradient(level(H)) - delta)
    u = level(H)
    return jnp.where(T, l + (u - m_t), jnp.where(H, u - delta, l)), T


def casper_k_l(logits: jax.Array, allowed: jax.Array, k: int, delta: float = 2.0):
    """The layer: (z, T) with z = softmax(P(log_softmax(logits))), T ⊆ S the top-k support."""
    lp, T = project_logits(jax.nn.log_softmax(logits, axis=-1), allowed, k, delta)
    return jax.nn.softmax(lp, axis=-1), T
