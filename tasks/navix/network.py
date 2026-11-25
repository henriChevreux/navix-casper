"""The actor-critic network: symbolic observation -> (action logits, value)."""
from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp

from env import NUM_ACTIONS


class ActorCritic(nn.Module):
    hidden: int = 128

    @nn.compact
    def __call__(self, obs):
        # symbolic observation (H, W, 3): one-hot entity tag (channel 0) and entity state
        # (channel 2, e.g. the player's direction); colour (channel 1) is dropped
        x = jnp.concatenate([jax.nn.one_hot(obs[..., 0], 11), jax.nn.one_hot(obs[..., 2], 4)], -1)
        x = x.reshape(x.shape[:-3] + (-1,))
        a = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(x))
        a = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(a))
        logits = _dense(NUM_ACTIONS, 0.01)(a)
        c = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(x))
        c = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(c))
        value = _dense(1, 1.0)(c)[..., 0]
        return logits, value


def _dense(n, scale):
    return nn.Dense(n, kernel_init=nn.initializers.orthogonal(scale))
