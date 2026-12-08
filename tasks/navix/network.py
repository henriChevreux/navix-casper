"""The actor-critic network: symbolic observation -> (action logits, value)."""
from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp


class ActorCritic(nn.Module):
    num_actions: int = 3
    hidden: int = 128
    rule_head: bool = False  # add a rule head r(x), returned third (amortised CASPER-k, train.py)
    rule_shared: bool = False  # rule head = a linear readout on the actor trunk instead of a separate tower
    rule_alpha: float = 1.0  # with rule_shared: gradient into the trunk from the rule head, scaled by alpha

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
        if self.rule_shared:
            # alpha-shared rule head: G_alpha(a) = sg(a) + alpha (a - sg(a)) is the identity forward and scales
            # the rule loss's gradient into the actor trunk by alpha (0: trunk untouched, 1: full sharing)
            sg = jax.lax.stop_gradient(a)
            return logits, value, _dense(self.num_actions, 0.01)(sg + self.rule_alpha * (a - sg))
        r = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(x))
        r = nn.tanh(_dense(self.hidden, jnp.sqrt(2))(r))
        return logits, value, _dense(self.num_actions, 0.01)(r)


def _dense(n, scale):
    return nn.Dense(n, kernel_init=nn.initializers.orthogonal(scale))


def skew_policy_bias(params, action: int, prob: float):
    """Set the policy head's bias so that, at initialisation, softmax(logits) puts `prob` on `action` and spreads
    the rest evenly (the logit kernel starts at scale 0.01, so this holds at every state). action < 0: unchanged."""
    if action < 0:
        return params
    n = params["params"]["Dense_2"]["bias"].shape[0]  # Dense_2 = the policy logits (Dense_0, Dense_1: actor tower)
    b = jnp.zeros(n).at[action].set(jnp.log(prob * (n - 1) / (1.0 - prob)))
    new = jax.tree.map(lambda x: x, params)
    new["params"]["Dense_2"]["bias"] = b
    return new

