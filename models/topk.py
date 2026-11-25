"""Top-k helpers shared by the models."""
from __future__ import annotations

import jax
import jax.numpy as jnp


def topk_mask(scores: jax.Array, k: int) -> jax.Array:
    """Boolean mask of the k largest entries along the last axis (any batch shape)."""
    flat = scores.reshape(-1, scores.shape[-1])
    _, idx = jax.lax.top_k(flat, k)
    mask = jax.vmap(lambda i: jnp.zeros(flat.shape[-1], bool).at[i].set(True))(idx)
    return mask.reshape(scores.shape)


def topk_in_allowed(p: jax.Array, allowed: jax.Array, k: int) -> jax.Array:
    """The k most likely allowed actions (fewer if |S| < k)."""
    return topk_mask(jnp.where(allowed, p, -1.0), k) & allowed


def topk_sampler(z: jax.Array, T: jax.Array) -> jax.Array:
    """The distribution the agent samples from: z restricted to the support T, renormalised."""
    q = jnp.where(T, jnp.maximum(z, 0.0), 0.0)
    return q / jnp.maximum(q.sum(-1, keepdims=True), 1e-12)
