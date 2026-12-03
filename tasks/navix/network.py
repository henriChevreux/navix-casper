"""The actor-critic network: symbolic observation -> (action logits, value)."""
from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp


class ActorCritic(nn.Module):
    num_actions: int = 3
    hidden: int = 128
    rule_head: bool = False  # add a separate rule tower r(x), returned third (amortised CASPER-k, train.py)

    @nn.compact
    def __call__(self, obs):
        # symbolic observation (H, W, C): one-hot entity tag (channel 0) and entity state
        # (channel 2, e.g. the player's direction); colour (channel 1) is dropped; any further
        # channels (the target marker of the mission tasks) are passed through as they are
        x = jnp.concatenate([jax.nn.one_hot(obs[..., 0], 11), jax.nn.one_hot(obs[..., 2], 4),
                             obs[..., 3:].astype(jnp.float32)], -1)
        x = x.reshape(x.shape[:-3] + (-1,))
        a = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(x))
        a = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(a))
        logits = _dense(self.num_actions, 0.01)(a)
        c = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(x))
        c = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(c))
        value = _dense(1, 1.0)(c)[..., 0]
        if not self.rule_head:
            return logits, value
        r = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(x))
        r = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(r))
        return logits, value, _dense(self.num_actions, 0.01)(r)


def _dense(n, scale):
    return nn.Dense(n, kernel_init=nn.initializers.orthogonal(scale))
