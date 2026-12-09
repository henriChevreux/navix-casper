"""Gradient bookkeeping for the rule head: the rule part of the loss vs the rest, as separate gradients.

Every train.py's loss_fn logs `reg_total`: the regularizer part of its loss (lambda * rule loss, the rule head's anchor and
the optional --rule-beta term). Its gradient g_rule and that of everything else, g_task (PPO actor, critic, entropy), sum to the
full gradient. Two uses, both off by default (they cost one more backward pass per minibatch):
  --clip-separate  clip g_task and g_rule to --max-grad-norm separately instead of their sum jointly, so a large rule
                   gradient cannot shrink PPO's step through the shared clipping factor.
  --grad-probe     log, per minibatch, the interference between the two on the actor trunk (Dense_0, Dense_1):
        grad_dot_trunk       <g_task, g_rule>: its sign is the sign of the first-order change of the task loss caused by
                             a rule step (-<g_task, g_rule>): POSITIVE dot = positive interference (the rule step also
                             lowers the task loss), negative = the rule step raises it
        grad_cos_trunk       the cosine of the two (rho of casper_k/alpha_sharing.tex)
        grad_norm2_{task,rule}_trunk   squared norms, to pool cosines over minibatches
        grad_norm_{task,rule,all}      norms over all parameters
        joint_clip_scale     min(1, max_grad_norm / ||g_all||): the factor the joint clipping applies to PPO's gradient
  The rule gradient on the trunk scales with --rule-alpha, so probe with --rule-alpha 1 (the cosine does not depend on it).
Training is unchanged by --grad-probe alone (g_all is the same gradient, see tests/test_train.py).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

TRUNK = ("Dense_0", "Dense_1")  # the actor trunk in every network (the rule readout and the task logits come after)


def _leaves(tree):
    return jax.tree.leaves(tree)


def norm2(tree):
    return sum(jnp.vdot(x, x) for x in _leaves(tree))


def dot(a, b):
    return sum(jnp.vdot(x, y) for x, y in zip(_leaves(a), _leaves(b)))


def clip_global(tree, max_norm):
    scale = jnp.minimum(1.0, max_norm / (jnp.sqrt(norm2(tree)) + 1e-6))
    return jax.tree.map(lambda x: x * scale, tree)


def part_grads(loss_fn, params, *args):
    """(logs, g_all, g_task, g_rule) of loss_fn(params, *args) -> (total, logs with "reg_total")."""
    (_, logs), g_all = jax.value_and_grad(loss_fn, has_aux=True)(params, *args)
    g_rule = jax.grad(lambda p: loss_fn(p, *args)[1]["reg_total"])(params)
    return logs, g_all, jax.tree.map(jnp.subtract, g_all, g_rule), g_rule


def probe_logs(g_task, g_rule, g_all, max_norm):
    trunk = lambda g: {k: g["params"][k] for k in TRUNK}  # noqa: E731
    a, b = trunk(g_task), trunk(g_rule)
    d, na, nb = dot(a, b), norm2(a), norm2(b)
    n_all = jnp.sqrt(norm2(g_all))
    return dict(grad_dot_trunk=d, grad_cos_trunk=d / (jnp.sqrt(na * nb) + 1e-12),
                grad_norm2_task_trunk=na, grad_norm2_rule_trunk=nb,
                grad_norm_task=jnp.sqrt(norm2(g_task)), grad_norm_rule=jnp.sqrt(norm2(g_rule)), grad_norm_all=n_all,
                joint_clip_scale=jnp.minimum(1.0, max_norm / (n_all + 1e-6)))


def step_grads(cfg, loss_fn, params, *args):
    """(logs, grads) for one minibatch under --clip-separate / --grad-probe (plain value_and_grad when both are off)."""
    if not (cfg.clip_separate or cfg.grad_probe):
        (_, logs), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, *args)
        return logs, grads
    logs, grads, g_task, g_rule = part_grads(loss_fn, params, *args)
    if cfg.grad_probe:
        logs = dict(logs, **probe_logs(g_task, g_rule, grads, cfg.max_grad_norm))
    if cfg.clip_separate:
        grads = jax.tree.map(jnp.add, clip_global(g_task, cfg.max_grad_norm), clip_global(g_rule, cfg.max_grad_norm))
    return logs, grads
