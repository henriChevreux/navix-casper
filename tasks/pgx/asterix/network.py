"""The actor-critic network: the flattened 10 x 10 x 4 MinAtar Asterix grid -> (action logits, value).

The NAVIX network's shape (tasks/navix/network.py): separate actor and critic MLPs, 2 tanh layers,
orthogonal init (gains sqrt 2, 0.01 for the logits, 1 for the value).
"""
from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp


class ActorCritic(nn.Module):
    num_actions: int = 5
    hidden: int = 256
    rule_head: bool = False  # add a rule head r(x), returned third (amortised CASPER-k, train.py)
    rule_shared: bool = False  # rule head = a linear readout on the actor trunk instead of a separate tower
    rule_alpha: float = 1.0  # with rule_shared: gradient into the trunk from the rule head, scaled by alpha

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
        if self.rule_shared:
            # alpha-shared rule head: G_alpha(a) = sg(a) + alpha (a - sg(a)) is the identity forward and scales
            # the rule loss's gradient into the actor trunk by alpha (0: trunk untouched, 1: full sharing)
            sg = jax.lax.stop_gradient(a)
            return logits, value, _dense(self.num_actions, 0.01)(sg + self.rule_alpha * (a - sg))
        r = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(obs))
        r = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(r))
        return logits, value, _dense(self.num_actions, 0.01)(r)


def _dense(n, scale):
    return nn.Dense(n, kernel_init=nn.initializers.orthogonal(scale))
