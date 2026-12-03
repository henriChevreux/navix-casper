"""The actor-critic network: the Craftax-Classic symbolic observation (1345 floats) -> (action logits, value).

The NAVIX network's shape (tasks/navix/network.py): separate actor and critic MLPs, 2 tanh layers,
orthogonal init (gains sqrt 2, 0.01 for the logits, 1 for the value).
"""
from __future__ import annotations

import flax.linen as nn
import jax.numpy as jnp


class ActorCritic(nn.Module):
    num_actions: int = 17
    hidden: int = 512
    rule_head: bool = False  # add a separate rule tower r(x), returned third (amortised CASPER-k, train.py)

    @nn.compact
    def __call__(self, obs):
        a = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(obs))
        a = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(a))
        logits = _dense(self.num_actions, 0.01)(a)
        c = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(obs))
        c = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(c))
        value = _dense(1, 1.0)(c)[..., 0]
        if not self.rule_head:
            return logits, value
        r = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(obs))
        r = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(r))
        return logits, value, _dense(self.num_actions, 0.01)(r)


def _dense(n, scale):
    return nn.Dense(n, kernel_init=nn.initializers.orthogonal(scale))
