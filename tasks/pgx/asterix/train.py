"""PPO with top-k sampling on MinAtar Asterix (Pgx), many seeds in parallel; every run is evaluated
with and without each constraining layer.

    python tasks/pgx/asterix/train.py --model casper_k --reg casper_restoration --reg-lambda 1 \
        --seeds 64 --out runs/pgx/asterix/main/casper1

The Asterix counterpart of tasks/pgx/seaquest/train.py (and of tasks/navix/train.py): the same
methods, the same PPO, the same evaluation settings, the whole training as one jitted function of a
PRNG key, vmapped over --seed-chunk seeds at a time. The score replaces the success rate. The same
seed gives the same initial network and the same env resets for every method, so methods are paired
seed by seed.

A method is the layer used in training (--model: none, masking, casper_k or casper_k_l, see models/)
plus a regularizer (--reg, see models/reg/). Every Config field is a flag (e.g. --budget 1000000).

CASPER-k-L (--model casper_k_l --reg casper_l_restoration, models/casper_k_l.py): CASPER-k in logit
space (gamma = 1). Margin --casper-delta on logits: every forbidden logit must be delta below the
weakest of the top-k allowed ones (a probability ratio of e^-delta). Its execution is masking's (same
actions, same probabilities), so a CASPER-k-L run is evaluated with masking for Train + Inference; the
method only changes what the raw network learns, through the logit-space restoration
1/2 ||P(l) - l||^2. Unlike the probability-space restoration, that loss is not small for a flat
output, the shortcut that makes CASPER-k collapse at large lambda_r on Asterix. Every run logs
curve/logit_restoration (the CASPER-k-L restoration of its raw policy, whichever method it trained).

Rule head (--rule-head, amortised CASPER-k): the agent acts with --model's layer (masking in the grid) on a
task head trained by PPO with no regularizer. A separate rule head r(x) is trained by reg_lambda times the
restoration of the combined logits logits.detach() + r (--rule-restoration prob: CASPER-k restoration of
their softmax; logit: CASPER-k-L restoration, margin --casper-delta; sl: semantic loss -log P_S of their
softmax), plus rule_anchor_coef * 1/2 ||r_S||^2 (--rule-head-shared: r is a linear readout on the actor trunk,
whose gradient from the rule loss is scaled by --rule-alpha; the alpha-shared rule head, ruleheadA<alpha>),
which pulls r to 0 on allowed actions. With no layer (Train-Only) the agent uses logits + r, and the
greedy_violation_rate and allowed_mass metrics are computed on that policy.

Rule (env.py): never move into a collision (an action that ends the step on an enemy).
k (--k, default 3): with 5 actions the rule forbids 1 of them on 93% of the steps where it applies
(2 or more on the rest; random play), so |S| >= 3 on 98.5% of those steps and CASPER-k works in its
normal regime (the top 3 chosen among the allowed moves); top-3 of 5 still truncates the policy, as
top-2 of 3 does in NAVIX. --k 4 is the NAVIX-like choice (k = |A| - 1: the forbidden move ranked last).
Policy: logits -> p = softmax -> layer -> (z, T) -> q = z restricted to the top-k set T.
Behaviour policy (training only): pi = (1 - explore_eps) * q + explore_eps * Uniform(E), E = S when
training with a layer, all actions without one. PPO's ratio and entropy use pi.
Training loss: PPO (clipped actor + critic - entropy) + reg_lambda * reg(p, z, S). Rewards are used
as they are (MinAtar's: 1 per gold).

Gate (--casper-gate, CASPER-k runs only). On the steps where the rule forbids nothing (S = all actions,
most Asterix steps), any top-k set is allowed, yet CASPER-k still edits p whenever its k-th and
(k+1)-th actions are within the margin, and restoration then trains the network on that edit, which
has nothing to do with the rule. The gate switches this off:
    none    CASPER-k and restoration on every step (the default, as before)
    loss    restoration only on rule-active steps: 1/2 ||z - p||^2 is replaced by 0 on the other steps
            (still averaged over all steps, so the gradient on rule-active steps is unchanged);
            CASPER-k itself still acts on every step
    layer   CASPER-k only on rule-active steps: z = p (plain top-k sampling) on the other steps, in
            training and when this run is evaluated with CASPER-k at inference; restoration is then 0
            there by itself. The guarantee is unchanged (with S = all actions it holds for any p).

The gate and the tilt below were tested once (Asterix, 2026-12-02: no meaningful gain) and are kept
for reference only, not used in further experiments.

Tilt (--casper-gamma, CASPER-k runs only): gamma-tilted margins z_t >= z_j + e + gamma (p_t - m_T)
(models/casper_k.py). With gamma = 0 (default) every member of T that CASPER-k edits is set to the
same level, so the policy inside T is flat and its gradient carries no ranking, and restoration
teaches the network that flattening (bandit evidence in the project notes). gamma = 1 keeps the
differences among T exactly. Used in training and when this run is evaluated with CASPER-k at
inference (runs trained with another layer are evaluated with gamma = 0). The guarantee holds for any
gamma in [0, 1].

Evaluation: the trained network acts by top-k sampling from q (no exploration) with each inference
layer in INFERENCE (no layer, masking, casper_k), whichever layer it was trained with, for one full
game per env (every env runs until its game ends, at most eval_max_steps steps; games cut by that cap
are not counted):
    every --curve-every updates, --curve-envs games   -> curve_eval/<layer>/<metric>  (NaN in between)
    after training, --eval-envs games                 -> eval/<layer>/<metric>
Metrics: episode_return (game score), episode_length (steps), episodes, n_rule_active,
rule_active_per_episode (rule-active steps per game), rule_active_frac, violation_rate (executed
forbidden actions / rule-active steps; 0 with a layer by construction; here a violation is a death),
greedy_violation_rate (rule-active steps where argmax p is forbidden), allowed_mass (the network's own
probability of the allowed actions on rule-active steps). Rates over rule-active steps (and over games)
are NaN when there were none. The training rollouts' own metrics and losses are in curve/<metric>, one
per update.
While it trains, train.log gets a progress line every --progress-every updates (update, time
elapsed and left, training score and violation; evaluation results at evaluation updates).
Writes <out>/results.npz (curve/*, curve_eval/*, eval/*, env_steps, seeds) and <out>/config.json.
The full grid is tasks/pgx/asterix/run_casper.sh.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# Runnable entry point: put the repository root (for models/) and this task's directory on the path.
_ROOT = _Path(__file__).resolve().parents[3]
for _d in (_ROOT, _Path(__file__).resolve().parent):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from dataclasses import asdict, dataclass, fields  # noqa: E402
from pathlib import Path  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

from env import NUM_ACTIONS, RULES, allowed_actions, make_env, reset, step  # noqa: E402
from models import MODELS, apply_model, casper_k_l, topk_mask, topk_sampler  # noqa: E402
from models.reg import REGS, apply_reg, casper_l_restoration  # noqa: E402
from network import ActorCritic  # noqa: E402
from models.rule_grads import step_grads  # noqa: E402

INFERENCE = MODELS  # every run is evaluated with each of these at inference: none, masking, casper_k
TRAIN_MODELS = MODELS + ("casper_k_l",)  # CASPER-k-L executes as masking, so it is not a separate inference layer
TRAIN_REGS = REGS + ("casper_l_restoration",)
GATES = ("none", "loss", "layer")
RATES = ("episodes", "episode_return", "episode_length", "n_rule_active", "rule_active_per_episode",
         "rule_active_frac", "violation_rate", "greedy_violation_rate", "allowed_mass")


@dataclass(frozen=True)
class Config:
    model: str = "casper_k"  # layer in training: none | masking | casper_k                (models/)
    reg: str = "casper_restoration"  # none | casper_restoration | semantic_loss  (models/reg/)
    reg_lambda: float = 1.0  # weight of the regularizer
    k: int = 3  # top-k sampling (see the module docstring)
    explore_eps: float = 0.05  # uniform exploration mixed into the behaviour policy
    casper_eps: float = 1e-3  # CASPER-k margin
    casper_delta: float = 2.0  # CASPER-k-L margin, on logits
    casper_gate: str = "none"  # none | loss | layer: CASPER-k / restoration on rule-active steps only (see above)
    casper_gamma: float = 0.0  # CASPER-k margin tilt (see above); 0 = CASPER-k, 1 = keep the ranking inside T
    rule: str = "no_collision"  # (env.py)
    budget: int = 10_000_000  # env steps per seed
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
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 256
    rule_head: bool = False  # amortised CASPER-k: the regularizer trains a separate rule head only (see loss_fn)
    rule_anchor_coef: float = 0.1  # with --rule-head: weight of 1/2 ||r_S||^2, which pulls r to 0 on allowed actions
    rule_restoration: str = "prob"  # with --rule-head: prob (CASPER-k restoration) | logit (CASPER-k-L, --casper-delta) | sl (semantic loss)
    rule_head_shared: bool = False  # with --rule-head: r = linear readout on the actor trunk (alpha-shared rule head)
    rule_alpha: float = 1.0  # with --rule-head-shared: scale of the rule loss's gradient into the trunk, in [0, 1]
    rule_beta: float = 0.0  # with --rule-head: weight of a rule loss on the TASK logits too (see loss_fn); 0 = none
    rule_beta_type: str = "logit"  # that loss: logit (CASPER-k-L restoration of the task logits) | sl (semantic loss -log P_S)
    clip_separate: bool = False  # clip the rule part of the gradient and the rest separately (models/rule_grads.py)
    grad_probe: bool = False  # log the gradient interference between them (curve/grad_*, models/rule_grads.py)
    sticky: float = 0.1  # sticky-action probability (MinAtar's default)
    max_episode_steps: int = 10_000  # steps per game
    eval_envs: int = 64  # games in the final evaluation, per inference layer
    eval_max_steps: int = 10_000  # steps an evaluation runs at most
    curve_every: int = 200  # updates between two evaluations for the training curves
    progress_every: int = 50  # updates between two progress lines in train.log (0 = off)
    curve_envs: int = 16  # games per training-curve evaluation, per inference layer


def _log_prob(q, action):
    return jnp.log(jnp.maximum(jnp.take_along_axis(q, action[..., None], -1)[..., 0], 1e-8))


def _sample(key, q):
    return jax.random.categorical(key, jnp.where(q > 0, jnp.log(jnp.maximum(q, 1e-30)), -jnp.inf))


def _is_allowed(allowed, action):
    return jnp.take_along_axis(allowed, action[..., None], -1)[..., 0]


def _rates(n_steps, n_rule, violations, greedy, mass, n_games, score, length):
    """The metrics from summed counts (NaN where the denominator is 0)."""
    per = lambda x, n: jnp.where(n > 0, x / jnp.maximum(n, 1), jnp.nan)  # noqa: E731
    f = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
    return dict(episodes=f(n_games), episode_return=per(score, n_games), episode_length=per(length, n_games),
                n_rule_active=f(n_rule), rule_active_per_episode=per(f(n_rule), n_games),
                rule_active_frac=per(f(n_rule), n_steps), violation_rate=per(violations, n_rule),
                greedy_violation_rate=per(greedy, n_rule), allowed_mass=per(mass, n_rule))


def make_train(cfg: Config, progress=None):
    """Returns (train, num_updates); train(key) -> {"curve": ..., "curve_eval": ..., "eval": ...}.
    progress: called from inside the jitted training (jax.debug.callback) every cfg.progress_every
    updates and at every training-curve evaluation, once per seed (see Progress)."""
    if cfg.model not in TRAIN_MODELS or cfg.reg not in TRAIN_REGS or cfg.rule not in RULES:
        raise ValueError(f"unknown model {cfg.model!r}, regularizer {cfg.reg!r} or rule {cfg.rule!r}")
    if cfg.casper_gate not in GATES or (cfg.casper_gate != "none" and cfg.model != "casper_k"):
        raise ValueError(f"--casper-gate {cfg.casper_gate!r}: one of {GATES}, and not 'none' only with --model casper_k")
    if not 0.0 <= cfg.casper_gamma <= 1.0 or (cfg.casper_gamma and cfg.model != "casper_k"):
        raise ValueError(f"--casper-gamma {cfg.casper_gamma}: in [0, 1], and non-zero only with --model casper_k")
    env = make_env(cfg.sticky)
    if cfg.rule_beta < 0 or cfg.rule_beta_type not in ("logit", "sl") or (cfg.rule_beta > 0 and not cfg.rule_head):
        raise ValueError("--rule-beta needs --rule-head true, is >= 0, and --rule-beta-type is logit or sl")
    if cfg.rule_head_shared and not cfg.rule_head:
        raise ValueError("--rule-head-shared needs --rule-head true")
    if not 0.0 <= cfg.rule_alpha <= 1.0:
        raise ValueError(f"--rule-alpha {cfg.rule_alpha}: must be in [0, 1]")
    net = ActorCritic(num_actions=NUM_ACTIONS, hidden=cfg.hidden, rule_head=cfg.rule_head,
                      rule_shared=cfg.rule_head_shared, rule_alpha=cfg.rule_alpha)
    num_updates = cfg.budget // (cfg.num_envs * cfg.num_steps)
    v_allowed = jax.vmap(lambda s: allowed_actions(s, cfg.rule))

    if cfg.rule_restoration not in ("prob", "logit", "sl"):
        raise ValueError(f"--rule-restoration {cfg.rule_restoration!r}: prob, logit or sl")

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
        if layer == "casper_k_l":
            z, T = casper_k_l(logits, allowed, cfg.k, cfg.casper_delta)
            return p, z, T, topk_sampler(z, T)
        z, T = apply_model(layer, p, allowed, cfg.k, cfg.casper_eps, cfg.casper_gamma if layer == cfg.model else 0.0)
        if layer == "casper_k" and cfg.casper_gate == "layer":  # plain top-k where nothing is forbidden
            active = ~allowed.all(-1, keepdims=True)
            z, T = jnp.where(active, z, p), jnp.where(active, T, topk_mask(p, cfg.k))
        return p, z, T, topk_sampler(z, T)

    def gated(p, z, allowed):
        """The layer output the regularizers see: z, or p on steps with nothing forbidden (gate)."""
        if cfg.casper_gate == "none":
            return z
        return jnp.where(~allowed.all(-1, keepdims=True), z, p)

    def behaviour(q, allowed):
        explore = allowed if cfg.model != "none" else jnp.ones_like(allowed)
        return (1.0 - cfg.explore_eps) * q + cfg.explore_eps * explore / explore.sum(-1, keepdims=True)

    def env_step(params, carry, layer, explore):
        """One step of every env, acting with `layer` (plus exploration when training)."""
        obs, state, key = carry
        key, k_act, k_env = jax.random.split(key, 3)
        allowed = v_allowed(state)
        logits, value, r = forward(params, obs)
        p, z, T, q = policy(raw_logits(logits, r) if layer == "none" else logits, allowed, layer)
        p_raw = p if (r is None or layer == "none") else jax.nn.softmax(raw_logits(logits, r), axis=-1)
        if explore:
            q = behaviour(q, allowed)
        action = _sample(k_act, q)
        rule_active = ~allowed.all(-1)
        nobs, nstate, reward, done, info = jax.vmap(lambda s, a, k: step(env, s, a, k, cfg.max_episode_steps))(
            state, action, jax.random.split(k_env, action.shape[0]))
        out = dict(obs=obs, allowed=allowed, action=action, logq=_log_prob(q, action), value=value,
                   reward=reward, done=done, game_over=info["game_over"], score=info["score"],
                   length=info["length"], rule_active=rule_active,
                   violation=rule_active & ~_is_allowed(allowed, action),
                   greedy_violation=rule_active & ~_is_allowed(allowed, jnp.argmax(p_raw, -1)),
                   mass=jnp.where(rule_active, (p_raw * allowed).sum(-1), 0.0))
        return (nobs, nstate, key), out

    def rollout_rates(traj):
        g = traj["game_over"]
        return _rates(traj["rule_active"].size, traj["rule_active"].sum(), traj["violation"].sum(),
                      traj["greedy_violation"].sum(), traj["mass"].sum(), g.sum(), (traj["score"] * g).sum(),
                      (traj["length"] * g).sum())

    def evaluate(params, key, layer, n_envs):
        """One game per env (at most eval_max_steps steps), acting with `layer`."""
        k_reset, k_steps = jax.random.split(key)
        obs, state = jax.vmap(lambda k: reset(env, k))(jax.random.split(k_reset, n_envs))
        zeros = jnp.zeros((), jnp.float32)
        init = dict(carry=(obs, state, k_steps), running=jnp.ones(n_envs, bool), t=jnp.zeros((), jnp.int32),
                    n_steps=zeros, n_rule=zeros, violations=zeros, greedy=zeros, mass=zeros, n_games=zeros,
                    score=zeros, length=zeros)

        def cond(c):
            return c["running"].any() & (c["t"] < cfg.eval_max_steps)

        def body(c):
            carry, t = env_step(params, c["carry"], layer, False)
            run = c["running"]
            over = t["game_over"] & run  # each env counts its first game only
            add = lambda name, x: c[name] + jnp.where(run, x, 0).sum()  # noqa: E731
            return dict(carry=carry, running=run & ~over, t=c["t"] + 1, n_steps=c["n_steps"] + run.sum(),
                        n_rule=add("n_rule", t["rule_active"]), violations=add("violations", t["violation"]),
                        greedy=add("greedy", t["greedy_violation"]), mass=add("mass", t["mass"]),
                        n_games=c["n_games"] + over.sum(), score=c["score"] + jnp.where(over, t["score"], 0).sum(),
                        length=c["length"] + jnp.where(over, t["length"], 0).sum())

        c = jax.lax.while_loop(cond, body, init)
        return _rates(c["n_steps"], c["n_rule"], c["violations"], c["greedy"], c["mass"], c["n_games"],
                      c["score"], c["length"])

    def evaluate_all(params, key, n_envs):
        """Evaluate with every inference layer: {layer: rates}."""
        return {layer: evaluate(params, jax.random.fold_in(key, i), layer, n_envs)
                for i, layer in enumerate(INFERENCE)}

    def rule_head_reg(logits, r, allowed):
        """Amortised CASPER-k (--rule-head): the task head trains like the layer alone (PPO, no regularizer);
        the regularizer is applied to the combined logits with the task logits detached, so it trains only the
        rule head r, plus an anchor 1/2 ||r_S||^2 pulling r to 0 on allowed actions (every state).
        Returns (regularizer, CASPER-k-L restoration of the combined logits, anchor)."""
        l_c = jax.lax.stop_gradient(logits) + r
        logit_rest = casper_l_restoration(l_c, allowed, cfg.k, cfg.casper_delta)
        p_c = jax.nn.softmax(l_c, axis=-1)
        if cfg.rule_restoration == "logit":
            reg = logit_rest
        elif cfg.rule_restoration == "sl":  # semantic loss -log P_S of the combined policy
            reg = apply_reg("semantic_loss", p_c, p_c, allowed)
        else:
            z_c, _ = apply_model("casper_k", p_c, allowed, cfg.k, cfg.casper_eps)
            reg = apply_reg(cfg.reg, p_c, z_c, allowed)
        return reg, logit_rest, 0.5 * (jnp.where(allowed, r, 0.0) ** 2).sum(-1).mean()

    def loss_fn(params, batch, adv, targets):
        logits, value, r = forward(params, batch["obs"])
        p, z, T, q = policy(logits, batch["allowed"], cfg.model)
        pi = behaviour(q, batch["allowed"])
        logp = _log_prob(pi, batch["action"])
        ratio = jnp.exp(logp - batch["logq"])
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        actor = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv).mean()
        v_clip = batch["value"] + jnp.clip(value - batch["value"], -cfg.clip_eps, cfg.clip_eps)
        critic = 0.5 * jnp.maximum((value - targets) ** 2, (v_clip - targets) ** 2).mean()
        entropy = -jnp.where(pi > 0, pi * jnp.log(jnp.maximum(pi, 1e-30)), 0.0).sum(-1).mean()
        zr = gated(p, z, batch["allowed"])
        if cfg.rule_head:  # amortised CASPER-k: the regularizer trains only the rule head (see rule_head_reg)
            reg, logit_restoration, rule_anchor = rule_head_reg(logits, r, batch["allowed"])
        else:
            logit_restoration = casper_l_restoration(logits, batch["allowed"], cfg.k, cfg.casper_delta)
            reg = logit_restoration if cfg.reg == "casper_l_restoration" else apply_reg(cfg.reg, p, zr, batch["allowed"])
        reg_total = cfg.reg_lambda * reg
        if cfg.rule_head:
            reg_total = reg_total + cfg.rule_anchor_coef * rule_anchor
            if cfg.rule_beta > 0:  # beta: a dose of the rule loss on the task logits themselves (the logit channel)
                beta_term = (casper_l_restoration(logits, batch["allowed"], cfg.k, cfg.casper_delta) if cfg.rule_beta_type == "logit"
                             else apply_reg("semantic_loss", p, z, batch["allowed"]))
                reg_total = reg_total + cfg.reg_lambda * cfg.rule_beta * beta_term
        total = actor + cfg.vf_coef * critic - cfg.ent_coef * entropy + reg_total
        return total, dict(actor=actor, critic=critic, entropy=entropy, reg_total=reg_total,
                           # every regularizer is logged for every method, whichever one is trained
                           restoration=apply_reg("casper_restoration", p, zr, batch["allowed"]),  # as trained
                           # its two parts, whatever the gate: steps where the rule forbids something / all steps
                           restoration_rule_active=apply_reg(
                               "casper_restoration", p, jnp.where(~batch["allowed"].all(-1, keepdims=True), z, p),
                               batch["allowed"]),
                           restoration_all_steps=apply_reg("casper_restoration", p, z, batch["allowed"]),
                           semantic_loss=apply_reg("semantic_loss", p, z, batch["allowed"]),
                           logit_restoration=logit_restoration,
                           **({"rule_anchor": rule_anchor} if cfg.rule_head else {}),
                           approx_kl=((ratio - 1) - (logp - batch["logq"])).mean())

    def train(rng):
        rng, k_init, k_reset = jax.random.split(rng, 3)
        k_curve = jax.random.fold_in(k_reset, 1)  # independent of the training randomness
        obs, state = jax.vmap(lambda k: reset(env, k))(jax.random.split(k_reset, cfg.num_envs))
        params = net.init(k_init, obs)
        steps_per_update = cfg.num_minibatches * cfg.num_epochs
        lr = (lambda c: cfg.lr * (1.0 - (c // steps_per_update) / num_updates)) if cfg.anneal_lr else cfg.lr
        tx = optax.chain(*([] if cfg.clip_separate else [optax.clip_by_global_norm(cfg.max_grad_norm)]), optax.adam(lr, eps=1e-5))
        opt_state = tx.init(params)
        no_eval = {layer: dict.fromkeys(RATES, jnp.float32(jnp.nan)) for layer in INFERENCE}

        def update(carry, i):
            params, opt_state, env_carry = carry
            env_carry, traj = jax.lax.scan(lambda c, _: env_step(params, c, cfg.model, True),
                                           env_carry, None, cfg.num_steps)
            _, last_value, _ = forward(params, env_carry[0])

            def gae_step(c, t):
                gae, next_value = c
                delta = t["reward"] + cfg.gamma * next_value * (1 - t["done"]) - t["value"]
                gae = delta + cfg.gamma * cfg.gae_lambda * (1 - t["done"]) * gae
                return (gae, t["value"]), gae

            _, adv = jax.lax.scan(gae_step, (jnp.zeros_like(last_value), last_value),
                                  {k: traj[k] for k in ("reward", "done", "value")}, reverse=True)
            data = {k: traj[k] for k in ("obs", "allowed", "action", "logq", "value")}
            flat = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), (data, adv, adv + traj["value"]))
            n = cfg.num_envs * cfg.num_steps

            def epoch(c, k):
                perm = jax.random.permutation(k, n)
                minibatches = jax.tree.map(lambda x: x[perm].reshape((cfg.num_minibatches, -1) + x.shape[1:]), flat)

                def minibatch_step(c, mb):
                    params, opt_state = c
                    logs, grads = step_grads(cfg, loss_fn, params, *mb)
                    updates, opt_state = tx.update(grads, opt_state, params)
                    return (optax.apply_updates(params, updates), opt_state), logs

                return jax.lax.scan(minibatch_step, c, minibatches)

            obs, state, key = env_carry
            key, k_ep = jax.random.split(key)
            (params, opt_state), logs = jax.lax.scan(epoch, (params, opt_state),
                                                     jax.random.split(k_ep, cfg.num_epochs))
            metrics = dict(rollout_rates(traj), **jax.tree.map(jnp.mean, logs))
            # training-curve evaluation every curve_every updates and after the last one (NaN in between)
            due = ((i + 1) % cfg.curve_every == 0) | (i == num_updates - 1)
            curve_eval = jax.lax.cond(due, lambda: evaluate_all(params, jax.random.fold_in(k_curve, i), cfg.curve_envs),
                                      lambda: no_eval)
            if progress is not None and cfg.progress_every:
                show = ((i + 1) % cfg.progress_every == 0) | due
                jax.lax.cond(show, lambda: jax.debug.callback(
                    progress, i, metrics["episode_return"], metrics["violation_rate"],
                    {layer: curve_eval[layer]["episode_return"] for layer in INFERENCE},
                    curve_eval["none"]["violation_rate"], due), lambda: None)
            return (params, opt_state, (obs, state, key)), (metrics, curve_eval)

        (params, _, (_, _, rng)), (curve, curve_eval) = jax.lax.scan(
            update, (params, opt_state, (obs, state, rng)), jnp.arange(num_updates))
        return {"curve": curve, "curve_eval": curve_eval, "eval": evaluate_all(params, rng, cfg.eval_envs)}

    return train, num_updates


def _flatten(tree, prefix=""):
    """{"a": {"b": x}} -> {"a/b": x}"""
    out = {}
    for k, v in tree.items():
        out.update(_flatten(v, f"{prefix}{k}/") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


def _nanmean(x):
    x = np.asarray(x, float)
    return x[np.isfinite(x)].mean() if np.isfinite(x).any() else np.nan


class Progress:
    """Progress lines in train.log while a chunk of seeds trains (the training is one jitted call).

    Called through jax.debug.callback once per seed, with that seed's numbers; when every seed of the
    chunk has reported for an update, prints one line: update, elapsed time, estimated time left
    (extrapolated from the updates since the first line, so compilation is not counted), the training
    rollouts' score and violation (mean over seeds), and at evaluation updates the evaluation score with
    each inference layer and the violation without a layer."""

    def __init__(self, n_updates: int):
        self.n_updates = n_updates

    def start(self, seeds):
        self.seeds, self.t0, self.first, self.buf = seeds, time.time(), None, defaultdict(list)

    def __call__(self, i, train_score, train_violation, eval_score, eval_violation, due):
        i = int(i)
        rows = self.buf[i]
        rows.append((float(train_score), float(train_violation), {k: float(v) for k, v in eval_score.items()},
                     float(eval_violation), bool(due)))
        if len(rows) < len(self.seeds):
            return
        del self.buf[i]
        now = time.time()
        if self.first is None:
            self.first = (i, now)
            timing = f"{(now - self.t0) / 60:.1f} min (incl. compilation)"
        else:
            per_update = (now - self.first[1]) / (i - self.first[0])
            timing = f"{(now - self.t0) / 60:.1f} min, ~{per_update * (self.n_updates - i - 1) / 60:.1f} min left"
        line = (f"[seeds {self.seeds[0]}-{self.seeds[-1]}] update {i + 1}/{self.n_updates} "
                f"({(i + 1) / self.n_updates:.0%}) | {timing} | training: score "
                f"{_nanmean([r[0] for r in rows]):.2f}, violation {_nanmean([r[1] for r in rows]):.3f}")
        if rows[0][4]:
            line += (" | eval score " + ", ".join(f"{k} {_nanmean([r[2][k] for r in rows]):.2f}" for k in INFERENCE)
                     + f", violation without layer {_nanmean([r[3] for r in rows]):.3f}")
        print(line, flush=True)


def run(cfg: Config, seeds: np.ndarray, chunk: int, out: Path):
    """Train every seed (chunk at a time) and write out/results.npz."""
    progress = Progress(cfg.budget // (cfg.num_envs * cfg.num_steps))
    train, n_updates = make_train(cfg, progress)
    train_v = jax.jit(jax.vmap(train))
    t0, parts = time.time(), []
    for i in range(0, len(seeds), chunk):
        progress.start(seeds[i:i + chunk])
        parts.append(_flatten(jax.device_get(train_v(jax.vmap(jax.random.PRNGKey)(seeds[i:i + chunk])))))
        jax.effects_barrier()  # the last progress lines
        print(f"seeds {seeds[i]}-{seeds[min(i + chunk, len(seeds)) - 1]} done "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    results = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    env_steps = (np.arange(n_updates) + 1) * cfg.num_envs * cfg.num_steps
    np.savez(out / "results.npz", seeds=seeds, env_steps=env_steps, **results)
    dt = time.time() - t0
    steps = len(seeds) * n_updates * cfg.num_envs * cfg.num_steps
    summary = " | ".join(f"{layer}: score {_nanmean(results[f'eval/{layer}/episode_return']):.2f}, "
                         f"violation {_nanmean(results[f'eval/{layer}/violation_rate']):.3f}" for layer in INFERENCE)
    gate = (f" (gate: {cfg.casper_gate})" if cfg.casper_gate != "none" else "") + \
        (f" (gamma {cfg.casper_gamma:g})" if cfg.casper_gamma else "")
    print(f"{cfg.model} + {cfg.reg}{gate}: {len(seeds)} seeds x {n_updates} updates in {dt / 60:.1f} min "
          f"({steps / dt / 1e6:.2f}M env steps/s, incl. compilation and evaluations)\n"
          f"  at inference with {summary}", flush=True)


def main():
    parsers = {"int": int, "float": float, "str": str, "bool": lambda s: s.lower() in ("1", "true", "yes")}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="run folder")
    ap.add_argument("--seeds", type=int, default=16, help="number of seeds")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--seed-chunk", type=int, default=0, help="seeds trained at once (0 = all)")
    for f in fields(Config):
        choices = {"model": TRAIN_MODELS, "reg": TRAIN_REGS, "rule": RULES, "casper_gate": GATES}
        kw = dict(choices=choices[f.name]) if f.name in choices else {}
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
