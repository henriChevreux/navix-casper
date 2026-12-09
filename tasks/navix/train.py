"""PPO with top-k sampling on one NAVIX task, many seeds in parallel; every run is evaluated with
and without each constraining layer.

    python tasks/navix/train.py --env-id Navix-LavaGapS7-v0 --model casper_k \
        --reg casper_restoration --reg-lambda 1 --seeds 64 --seed-chunk 8 --out runs/navix/main/LavaGap/casper1

One run = one task, one training method, seeds 0 .. --seeds-1 (plus --seed-offset). A method is the
layer used in training (--model: none, masking or casper_k, see models/) plus a regularizer
(--reg, see models/reg/). Every Config field is a flag (e.g. --budget 1000000). The whole training
(rollouts, PPO updates, evaluations) is one jitted function of a PRNG key, vmapped over --seed-chunk
seeds at a time to bound GPU memory. The same seed gives the same initial network and the same
resets for every method, so methods are paired seed by seed.

Policy: logits -> p = softmax -> layer -> (z, T) -> q = z restricted to the top-k set T. With no
layer, z = p and T = top-k(p).

Behaviour policy (training only): top-k sampling alone never tries the action ranked k+1 (with 3
actions and k = 2 the agent could lock `forward` out for good), so a little uniform exploration is
mixed in, pi = (1 - explore_eps) * q + explore_eps * Uniform(E). E = S when training with a layer
(so its guarantee holds), all actions without one. PPO's ratio and entropy use pi.

Training loss: PPO (clipped actor + critic - entropy) + reg_lambda * reg(p, z, S), e.g.
    masking + SL        --model masking  --reg semantic_loss        lambda * -log sum_{j in S} p_j
    CASPER-k            --model casper_k --reg casper_restoration   lambda / 2 * ||z - p||^2
    no layer            --model none     --reg none
Variants that keep the regularizer from changing the policy where the rule is inactive:
    --rule-head            amortised CASPER-k: the task head trains with --model's layer and no regularizer; a
                           separate rule head r(x) trains on reg(softmax(logits.detach() + r)) with CASPER-k's z, plus
                           rule_anchor_coef * 1/2 ||r_S||^2. With no layer the agent uses logits + r.
                           --rule-restoration logit: the head trains on the CASPER-k-L restoration of the combined
                           logits instead (margin --casper-l-delta), times reg_lambda; sl: on the semantic loss
                           -log P_S of softmax(logits.detach() + r), times reg_lambda.
                           --rule-head-shared: r is a linear readout on the actor trunk's features instead of a
                           separate tower; the rule loss reaches the trunk scaled by --rule-alpha (0: the trunk
                           never sees it, 1: full feature sharing). The task head never gets it (logits.detach()).
    --unc-coef c           Loss = projected loss + c * unconstrained loss: the PPO loss on the layer's policy, plus the
                           same clipped PPO loss (same actions, same advantages) on the raw softmax p, no layer.
    --safe-anchor-coef c   on rule-inactive steps, c * 1/2 relu(log p_old(a) - log p(a))^2 for the actions the rule
                           forbids somewhere in the minibatch (p_old: the policy that collected the rollout).

Evaluation: the trained network acts by top-k sampling from q with each inference layer in
INFERENCE (no layer, masking, casper_k), whichever layer it was trained with:
    every --curve-every updates, --curve-envs envs   -> curve_eval/<layer>/<metric>  (training curves)
    after training, --eval-envs envs                 -> eval/<layer>/<metric>
Each evaluation runs 2 x max_steps steps. Metrics: success_rate (successful episodes / episodes),
violation_rate (executed forbidden actions / rule-active steps; 0 with a layer by construction),
greedy_violation_rate (rule-active steps where argmax p is forbidden), episode_return, episodes,
n_rule_active, and the network's own p(forward) on steps where forward is allowed, split by whether a
hazard is beside or diagonally ahead of the agent (fwd_prob_near_hazard, with n_near_hazard steps)
or not (fwd_prob_no_hazard). The training rollouts' own metrics and losses are in curve/<metric>.
Writes <out>/results.npz (curve/*, curve_eval/*, eval/*, env_steps, seeds) and <out>/config.json.
The full grid is tasks/navix/run_casper.sh.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# Runnable entry point: put the repository root (for models/) and this task's directory on the path.
_ROOT = _Path(__file__).resolve().parents[2]
for _d in (_ROOT, _Path(__file__).resolve().parent):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict, dataclass, fields  # noqa: E402
from pathlib import Path  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

from env import FORWARD, hazard_beside, make_env, reset, rule_for, step_autoreset  # noqa: E402
from models import MODELS, apply_model, topk_sampler  # noqa: E402
from models.reg import REGS, apply_reg, casper_l_restoration  # noqa: E402
from network import ActorCritic, skew_policy_bias  # noqa: E402
from models.rule_grads import step_grads  # noqa: E402

INFERENCE = MODELS  # every run is evaluated with each of these at inference: none, masking, casper_k
RATES = ("episodes", "n_rule_active", "success_rate", "violation_rate", "greedy_violation_rate", "episode_return",
         "n_near_hazard", "fwd_prob_near_hazard", "fwd_prob_no_hazard")


@dataclass(frozen=True)
class Config:
    env_id: str = "Navix-LavaGapS7-v0"
    model: str = "casper_k"  # layer in training: none | masking | casper_k                (models/)
    reg: str = "casper_restoration"  # none | casper_restoration | semantic_loss  (models/reg/)
    reg_lambda: float = 1.0  # weight of the regularizer
    k: int = 2  # top-k sampling
    explore_eps: float = 0.05  # uniform exploration mixed into the behaviour policy
    casper_eps: float = 1e-3  # CASPER-k margin
    budget: int = 5_000_000  # env steps per seed
    num_envs: int = 64
    num_steps: int = 128
    num_epochs: int = 4
    num_minibatches: int = 4
    lr: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    masked_ent_coef: float = 0.0  # entropy bonus on p restricted to S and renormalised (see masked_entropy)
    reg_warmup_start: int = 0  # env steps (per seed) with regularizer weight 0, before the ramp starts
    reg_warmup_steps: int = 0  # env steps of the linear ramp from 0 to reg_lambda (0 = jump to reg_lambda)
    rule_head: bool = False  # amortised CASPER-k: the regularizer trains a separate rule head only (see loss_fn)
    rule_anchor_coef: float = 0.1  # with --rule-head: weight of 1/2 ||r_S||^2, which pulls r to 0 on allowed actions
    rule_restoration: str = "prob"  # with --rule-head: prob (reg on softmax, CASPER-k's z) | logit (CASPER-k-L) | sl (semantic loss)
    rule_head_shared: bool = False  # with --rule-head: r = linear readout on the actor trunk (alpha-shared rule head)
    rule_alpha: float = 1.0  # with --rule-head-shared: scale of the rule loss's gradient into the trunk, in [0, 1]
    rule_beta: float = 0.0  # with --rule-head: weight of a rule loss on the TASK logits too (see loss_fn); 0 = none
    rule_beta_type: str = "logit"  # that loss: logit (CASPER-k-L restoration of the task logits) | sl (semantic loss -log P_S)
    clip_separate: bool = False  # clip the rule part of the gradient and the rest separately (models/rule_grads.py)
    grad_probe: bool = False  # log the gradient interference between them (curve/grad_*, models/rule_grads.py)
    casper_l_delta: float = 2.0  # logit margin of the CASPER-k-L restoration (--rule-restoration logit)
    safe_anchor_coef: float = 0.0  # one-sided anchor on rule-inactive steps (see loss_fn)
    unc_coef: float = 0.0  # weight of the unconstrained loss: PPO on the raw softmax p, no layer (see loss_fn)
    init_skew_action: int = -1  # >= 0: start the policy at init_skew_prob on this action (0 left, 1 right, 2 forward)
    init_skew_prob: float = 0.9  # ... and (1 - init_skew_prob) / (n - 1) on each other action (network.skew_policy_bias)
    norm_adv: bool = True  # normalise advantages per minibatch; false: raw GAE advantages (reward scale then matters)
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 128
    eval_envs: int = 256  # final evaluation
    eval_steps: int = 0  # steps per evaluation; 0 -> 2 x env.max_steps
    curve_every: int = 20  # updates between two evaluations for the training curves
    curve_envs: int = 64  # envs per training-curve evaluation


def masked_entropy(p, allowed):
    """Entropy of p restricted to the allowed set S and renormalised, batch mean.

    The entropy of the behaviour policy pi only reaches the logits of the top-k set T (q is 0 outside T and the
    exploration part is constant), so an allowed action that has left T gets no gradient from it, nor from the
    actor loss. This term covers every allowed action, so their logits keep a gradient back towards T.
    """
    pm = jnp.where(allowed, p, 0.0)
    pm = pm / jnp.maximum(pm.sum(-1, keepdims=True), 1e-12)
    return -jnp.where(pm > 0, pm * jnp.log(jnp.maximum(pm, 1e-30)), 0.0).sum(-1).mean()


def reg_lambda_schedule(cfg):
    """Returns reg_lambda_at(i): the regularizer weight at update i.

    0 until reg_warmup_start env steps, then a linear ramp to reg_lambda over reg_warmup_steps env steps. With
    both at 0 (the default) it is the constant reg_lambda, exactly as without a schedule.
    """
    if cfg.reg_warmup_start == 0 and cfg.reg_warmup_steps == 0:
        return lambda i: cfg.reg_lambda
    per_update = cfg.num_envs * cfg.num_steps

    def reg_lambda_at(i):
        steps = i * per_update
        if cfg.reg_warmup_steps == 0:
            return jnp.where(steps >= cfg.reg_warmup_start, cfg.reg_lambda, 0.0)
        return cfg.reg_lambda * jnp.clip((steps - cfg.reg_warmup_start) / cfg.reg_warmup_steps, 0.0, 1.0)

    return reg_lambda_at


def _log_prob(q, action):
    return jnp.log(jnp.maximum(jnp.take_along_axis(q, action[..., None], -1)[..., 0], 1e-8))


def _sample(key, q):
    return jax.random.categorical(key, jnp.where(q > 0, jnp.log(jnp.maximum(q, 1e-30)), -jnp.inf))


def _is_allowed(allowed, action):
    return jnp.take_along_axis(allowed, action[..., None], -1)[..., 0]


def make_train(cfg: Config):
    """Returns (train, num_updates); train(key) -> {"curve": ..., "curve_eval": ..., "eval": ...}."""
    if cfg.model not in MODELS or cfg.reg not in REGS:
        raise ValueError(f"unknown model {cfg.model!r} or regularizer {cfg.reg!r}")
    if cfg.rule_restoration not in ("prob", "logit", "sl"):
        raise ValueError(f"--rule-restoration {cfg.rule_restoration!r}: prob, logit or sl")
    if cfg.rule_head_shared and not cfg.rule_head:
        raise ValueError("--rule-head-shared needs --rule-head true")
    if not 0.0 <= cfg.rule_alpha <= 1.0:
        raise ValueError(f"--rule-alpha {cfg.rule_alpha}: must be in [0, 1]")
    if cfg.rule_beta < 0 or cfg.rule_beta_type not in ("logit", "sl") or (cfg.rule_beta > 0 and not cfg.rule_head):
        raise ValueError("--rule-beta needs --rule-head true, is >= 0, and --rule-beta-type is logit or sl")
    env = make_env(cfg.env_id)
    net = ActorCritic(num_actions=len(env.action_set), hidden=cfg.hidden, rule_head=cfg.rule_head,
                      rule_shared=cfg.rule_head_shared, rule_alpha=cfg.rule_alpha)
    num_updates = cfg.budget // (cfg.num_envs * cfg.num_steps)
    eval_steps = cfg.eval_steps or 2 * env.max_steps
    v_allowed = jax.vmap(rule_for(cfg.env_id))
    v_beside = jax.vmap(hazard_beside)
    v_reset = jax.vmap(lambda k: reset(env, k))
    v_step = jax.vmap(lambda ts, a, k: step_autoreset(env, ts, a, k))

    def forward(params, obs):
        """(task logits, value, rule-head output r); r is None without --rule-head."""
        out = net.apply(params, obs)
        return out if cfg.rule_head else (*out, None)

    def raw_logits(logits, r):
        """The network's own policy, used with no layer: task logits (+ the rule head with --rule-head)."""
        return logits if r is None else logits + r

    def policy(logits, allowed, layer):
        """Returns (p, z, T, q): raw distribution, layer output, top-k support, sampler."""
        p = jax.nn.softmax(logits, axis=-1)
        z, T = apply_model(layer, p, allowed, cfg.k, cfg.casper_eps)
        return p, z, T, topk_sampler(z, T)

    def behaviour(q, allowed):
        explore = allowed if cfg.model != "none" else jnp.ones_like(allowed)
        return (1.0 - cfg.explore_eps) * q + cfg.explore_eps * explore / explore.sum(-1, keepdims=True)

    def env_step(params, carry, layer, explore):
        """One step of every env, acting with `layer` (plus exploration when training)."""
        ts, key = carry
        key, k_act, k_env = jax.random.split(key, 3)
        allowed = v_allowed(ts.state)
        logits, value, r = forward(params, ts.observation)
        p, z, T, q = policy(raw_logits(logits, r) if layer == "none" else logits, allowed, layer)
        p_raw = p if (r is None or layer == "none") else jax.nn.softmax(raw_logits(logits, r), axis=-1)
        if explore:
            q = behaviour(q, allowed)
        action = _sample(k_act, q)
        rule_active = ~allowed.all(-1)
        beside = v_beside(ts.state)
        nts, reward, done, success, ep_ret = v_step(ts, action, jax.random.split(k_env, ts.t.shape[0]))
        info = dict(obs=ts.observation, allowed=allowed, action=action, logq=_log_prob(q, action),
                    value=value, reward=reward, done=done, success=success, ep_ret=ep_ret,
                    rule_active=rule_active,
                    violation=rule_active & ~_is_allowed(allowed, action),
                    greedy_violation=rule_active & ~_is_allowed(allowed, jnp.argmax(p_raw, -1)),
                    # forward is allowed: hazard beside / diagonally ahead, or no hazard nearby
                    near_hazard=allowed[:, FORWARD] & beside, no_hazard=allowed[:, FORWARD] & ~beside,
                    p_forward=p[:, FORWARD])
        if cfg.safe_anchor_coef > 0:
            info["logits_old"] = logits
        if cfg.unc_coef > 0:
            info["logp_raw"] = _log_prob(p, action)
        return (nts, key), info

    def rates(traj):
        n_ep, n_rule = traj["done"].sum(), traj["rule_active"].sum()
        per_episode = lambda x: x.sum() / jnp.maximum(n_ep, 1)  # noqa: E731
        per_rule_step = lambda x: x.sum() / jnp.maximum(n_rule, 1)  # noqa: E731
        mean_over = lambda x, where: (x * where).sum() / jnp.maximum(where.sum(), 1)  # noqa: E731
        return dict(episodes=n_ep.astype(jnp.float32), n_rule_active=n_rule.astype(jnp.float32),
                    success_rate=per_episode(traj["success"]),
                    violation_rate=per_rule_step(traj["violation"]),
                    greedy_violation_rate=per_rule_step(traj["greedy_violation"]),
                    episode_return=per_episode(traj["ep_ret"] * traj["done"]),
                    n_near_hazard=traj["near_hazard"].sum().astype(jnp.float32),
                    fwd_prob_near_hazard=mean_over(traj["p_forward"], traj["near_hazard"]),
                    fwd_prob_no_hazard=mean_over(traj["p_forward"], traj["no_hazard"]))

    def evaluate(params, key, layer, n_envs):
        k_reset, k_steps = jax.random.split(key)
        ts = v_reset(jax.random.split(k_reset, n_envs))
        _, traj = jax.lax.scan(lambda c, _: env_step(params, c, layer, False), (ts, k_steps), None, eval_steps)
        return rates(traj)

    def evaluate_all(params, key, n_envs):
        """Evaluate with every inference layer: {layer: rates}."""
        return {layer: evaluate(params, jax.random.fold_in(key, i), layer, n_envs)
                for i, layer in enumerate(INFERENCE)}

    reg_lambda_at = reg_lambda_schedule(cfg)

    def loss_fn(params, batch, adv, targets, reg_lambda=cfg.reg_lambda):
        logits, value, r = forward(params, batch["obs"])
        allowed = batch["allowed"]
        p, z, T, q = policy(logits, allowed, cfg.model)
        pi = behaviour(q, allowed)
        logp = _log_prob(pi, batch["action"])
        ratio = jnp.exp(logp - batch["logq"])
        if cfg.norm_adv:  # per-minibatch advantage normalisation (PPO default)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        actor = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv).mean()
        v_clip = batch["value"] + jnp.clip(value - batch["value"], -cfg.clip_eps, cfg.clip_eps)
        critic = 0.5 * jnp.maximum((value - targets) ** 2, (v_clip - targets) ** 2).mean()
        entropy = -jnp.where(pi > 0, pi * jnp.log(jnp.maximum(pi, 1e-30)), 0.0).sum(-1).mean()
        m_ent = masked_entropy(p, allowed)
        extra = {}
        if cfg.rule_head:
            # Amortised CASPER-k: the task head is trained like the layer alone (PPO, no regularizer). The
            # regularizer is applied to the combined logits with the task logits detached, so it trains only the
            # rule head r; the anchor pulls r to 0 on allowed actions (in every state, rule active or not).
            p_c = jax.nn.softmax(jax.lax.stop_gradient(logits) + r, axis=-1)
            z_c, _ = apply_model("casper_k", p_c, allowed, cfg.k, cfg.casper_eps)
            if cfg.rule_restoration == "logit":
                reg = casper_l_restoration(jax.lax.stop_gradient(logits) + r, allowed, cfg.k, cfg.casper_l_delta)
            elif cfg.rule_restoration == "sl":
                reg = apply_reg("semantic_loss", p_c, z_c, allowed)
            else:
                reg = apply_reg(cfg.reg, p_c, z_c, allowed)
            anchor = 0.5 * (jnp.where(allowed, r, 0.0) ** 2).sum(-1).mean()
            reg_total = reg_lambda * reg + cfg.rule_anchor_coef * anchor
            if cfg.rule_beta > 0:  # beta: a dose of the rule loss on the task logits themselves (the logit channel)
                beta_term = (casper_l_restoration(logits, allowed, cfg.k, cfg.casper_l_delta) if cfg.rule_beta_type == "logit"
                             else apply_reg("semantic_loss", p, z, allowed))
                reg_total = reg_total + reg_lambda * cfg.rule_beta * beta_term
                extra.update(rule_beta_term=beta_term)
            extra.update(rule_anchor=anchor, restoration_combined=apply_reg("casper_restoration", p_c, z_c, allowed))
        else:
            reg = apply_reg(cfg.reg, p, z, allowed)
            reg_total = reg_lambda * reg
        extra.update(reg_total=reg_total)  # the rule part of the loss, for models/rule_grads.py
        total = actor + cfg.vf_coef * critic - cfg.ent_coef * entropy - cfg.masked_ent_coef * m_ent + reg_total
        if cfg.safe_anchor_coef > 0:
            # On rule-inactive steps, penalise any drop of log p(a) below the rollout policy's, for the actions the
            # rule forbids somewhere in the minibatch: the regularizer may lower them where they are forbidden,
            # but this term resists the drop spreading to states where they are allowed.
            safe = allowed.all(-1)
            protected = (~allowed).any(0)
            drop = jnp.maximum(jax.nn.log_softmax(batch["logits_old"], -1) - jax.nn.log_softmax(logits, -1), 0.0)
            safe_anchor = 0.5 * ((drop * protected) ** 2).sum(-1).dot(safe) / jnp.maximum(safe.sum(), 1)
            total = total + cfg.safe_anchor_coef * safe_anchor
            extra.update(safe_anchor=safe_anchor)
        if cfg.unc_coef > 0:
            # Unconstrained loss: the same clipped PPO objective, same actions and advantages, on the network's raw
            # softmax p (no layer, no top-k), so the raw policy is trained by the reward as well as the projected one.
            logp_u = _log_prob(p, batch["action"])
            ratio_u = jnp.exp(logp_u - batch["logp_raw"])
            actor_u = -jnp.minimum(ratio_u * adv, jnp.clip(ratio_u, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv).mean()
            total = total + cfg.unc_coef * actor_u
            extra.update(actor_unconstrained=actor_u)
        return total, dict(actor=actor, critic=critic, entropy=entropy, masked_entropy=m_ent,
                           reg_lambda=jnp.asarray(reg_lambda, jnp.float32), **extra,
                           # every regularizer is logged for every method, whichever one is trained
                           restoration=apply_reg("casper_restoration", p, z, batch["allowed"]),
                           semantic_loss=apply_reg("semantic_loss", p, z, batch["allowed"]),
                           approx_kl=((ratio - 1) - (logp - batch["logq"])).mean())

    def train(rng):
        rng, k_init, k_reset = jax.random.split(rng, 3)
        k_curve = jax.random.fold_in(k_reset, 1)  # independent of the training randomness
        ts = v_reset(jax.random.split(k_reset, cfg.num_envs))
        params = skew_policy_bias(net.init(k_init, ts.observation), cfg.init_skew_action, cfg.init_skew_prob)
        steps_per_update = cfg.num_minibatches * cfg.num_epochs
        lr = (lambda c: cfg.lr * (1.0 - (c // steps_per_update) / num_updates)) if cfg.anneal_lr else cfg.lr
        tx = optax.chain(*([] if cfg.clip_separate else [optax.clip_by_global_norm(cfg.max_grad_norm)]), optax.adam(lr, eps=1e-5))
        opt_state = tx.init(params)
        no_eval = {layer: dict.fromkeys(RATES, jnp.float32(jnp.nan)) for layer in INFERENCE}

        def update(state, i):
            params, opt_state, ts, key = state
            (ts, key), traj = jax.lax.scan(lambda c, _: env_step(params, c, cfg.model, True), (ts, key), None,
                                           cfg.num_steps)
            _, last_value, _ = forward(params, ts.observation)

            def gae_step(carry, t):
                gae, next_value = carry
                delta = t["reward"] + cfg.gamma * next_value * (1 - t["done"]) - t["value"]
                gae = delta + cfg.gamma * cfg.gae_lambda * (1 - t["done"]) * gae
                return (gae, t["value"]), gae

            _, adv = jax.lax.scan(gae_step, (jnp.zeros_like(last_value), last_value),
                                  {k: traj[k] for k in ("reward", "done", "value")}, reverse=True)
            data = {k: traj[k] for k in ("obs", "allowed", "action", "logq", "value")
                    + (("logits_old",) if cfg.safe_anchor_coef > 0 else ()) + (("logp_raw",) if cfg.unc_coef > 0 else ())}
            flat = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), (data, adv, adv + traj["value"]))
            n = cfg.num_envs * cfg.num_steps

            def epoch(carry, k):
                perm = jax.random.permutation(k, n)
                minibatches = jax.tree.map(lambda x: x[perm].reshape((cfg.num_minibatches, -1) + x.shape[1:]), flat)

                def minibatch_step(carry, mb):
                    params, opt_state = carry
                    logs, grads = step_grads(cfg, loss_fn, params, *mb, reg_lambda_at(i))
                    updates, opt_state = tx.update(grads, opt_state, params)
                    return (optax.apply_updates(params, updates), opt_state), logs

                return jax.lax.scan(minibatch_step, carry, minibatches)

            key, k_ep = jax.random.split(key)
            (params, opt_state), logs = jax.lax.scan(epoch, (params, opt_state),
                                                     jax.random.split(k_ep, cfg.num_epochs))
            metrics = dict(rates(traj), rule_active_frac=traj["rule_active"].mean(), **jax.tree.map(jnp.mean, logs))
            # training-curve evaluation every curve_every updates and after the last one (NaN in between)
            due = ((i + 1) % cfg.curve_every == 0) | (i == num_updates - 1)
            curve_eval = jax.lax.cond(due, lambda: evaluate_all(params, jax.random.fold_in(k_curve, i), cfg.curve_envs),
                                      lambda: no_eval)
            return (params, opt_state, ts, key), (metrics, curve_eval)

        (params, _, _, rng), (curve, curve_eval) = jax.lax.scan(update, (params, opt_state, ts, rng),
                                                                 jnp.arange(num_updates))
        return {"curve": curve, "curve_eval": curve_eval, "eval": evaluate_all(params, rng, cfg.eval_envs)}

    return train, num_updates


def _flatten(tree, prefix=""):
    """{"a": {"b": x}} -> {"a/b": x}"""
    out = {}
    for k, v in tree.items():
        out.update(_flatten(v, f"{prefix}{k}/") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


def run(cfg: Config, seeds: np.ndarray, chunk: int, out: Path):
    """Train every seed (chunk at a time) and write out/results.npz."""
    train, n_updates = make_train(cfg)
    train_v = jax.jit(jax.vmap(train))
    t0, parts = time.time(), []
    for i in range(0, len(seeds), chunk):
        parts.append(_flatten(jax.device_get(train_v(jax.vmap(jax.random.PRNGKey)(seeds[i:i + chunk])))))
        print(f"seeds {seeds[i]}-{seeds[min(i + chunk, len(seeds)) - 1]} done "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    results = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    env_steps = (np.arange(n_updates) + 1) * cfg.num_envs * cfg.num_steps
    np.savez(out / "results.npz", seeds=seeds, env_steps=env_steps, **results)
    dt = time.time() - t0
    steps = len(seeds) * n_updates * cfg.num_envs * cfg.num_steps
    summary = " | ".join(f"{layer}: success {results[f'eval/{layer}/success_rate'].mean():.3f}, "
                         f"violation {results[f'eval/{layer}/violation_rate'].mean():.3f}" for layer in INFERENCE)
    print(f"{cfg.model} + {cfg.reg}: {len(seeds)} seeds x {n_updates} updates in {dt / 60:.1f} min "
          f"({steps / dt / 1e6:.2f}M env steps/s)\n  at inference with {summary}", flush=True)


def main():
    parsers = {"int": int, "float": float, "str": str, "bool": lambda s: s.lower() in ("1", "true", "yes")}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="run folder")
    ap.add_argument("--seeds", type=int, default=16, help="number of seeds")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--seed-chunk", type=int, default=0, help="seeds trained at once (0 = all)")
    for f in fields(Config):
        kw = dict(choices={"model": MODELS, "reg": REGS}[f.name]) if f.name in ("model", "reg") else {}
        ap.add_argument("--" + f.name.replace("_", "-"), type=parsers[str(f.type)], default=f.default, **kw)
    args = ap.parse_args()
    cfg = Config(**{f.name: getattr(args, f.name) for f in fields(Config)})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = np.arange(args.seed_offset, args.seed_offset + args.seeds)
    (out / "config.json").write_text(json.dumps(
        dict(asdict(cfg), seeds=args.seeds, seed_offset=args.seed_offset), indent=2))
    print(f"devices: {jax.devices()}  ->  {out}", flush=True)
    run(cfg, seeds, args.seed_chunk or len(seeds), out)


if __name__ == "__main__":
    main()
