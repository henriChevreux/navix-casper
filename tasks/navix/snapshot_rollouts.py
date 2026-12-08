"""Retrain one seed of one method with parameter snapshots, and record episodes from each snapshot.

    python tasks/navix/snapshot_rollouts.py --env-id Navix-LavaCrossingS9N2-v0 --model casper_k \
        --reg casper_restoration --reg-lambda 1 --budget 10000000 --seed 0 \
        --snapshots 0,250000,500000,1000000,2000000,3000000,4500000,6000000,8000000,10000000 \
        --episodes 5 --out runs/navix/snapshots/LavaCrossingS9N2/casper1_seed0

train.py does not keep parameters, so this re-runs the same update (same PRNG flow: the training-curve
evaluation in train.py draws from an independent key, so dropping it leaves the trajectory unchanged)
in chunks of updates, and keeps the parameters at the requested env-step counts.

At each snapshot:
  * --episodes episodes, acting as at evaluation (layer = the training layer, pure top-k sampling from
    q, no exploration). The same reset keys and sampling keys at every snapshot, so the same layouts.
    Every step stores the grid, the agent, p, z, T, q, the action, S and the value.
  * aggregate statistics over --stat-envs envs x 2 * max_steps steps (as train.py's evaluation).
Writes <out>/rollouts.json (for the viewer) and <out>/curve.npz (the training rollouts' metrics).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[2]
for _d in (_ROOT, _Path(__file__).resolve().parent):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from functools import partial  # noqa: E402
from dataclasses import fields  # noqa: E402
from pathlib import Path  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

from env import FORWARD, hazard_beside, make_env, reset, rule_for, step_autoreset  # noqa: E402
from models import apply_model, topk_sampler  # noqa: E402
from models.reg import apply_reg, casper_l_restoration  # noqa: E402
from network import ActorCritic, skew_policy_bias  # noqa: E402
from train import Config, _is_allowed, _log_prob, _sample, masked_entropy, reg_lambda_schedule  # noqa: E402


def build(cfg: Config):
    env = make_env(cfg.env_id)
    net = ActorCritic(num_actions=len(env.action_set), hidden=cfg.hidden, rule_head=cfg.rule_head)
    num_updates = cfg.budget // (cfg.num_envs * cfg.num_steps)
    rule = rule_for(cfg.env_id)
    v_allowed, v_beside = jax.vmap(rule), jax.vmap(hazard_beside)
    v_reset = jax.vmap(lambda k: reset(env, k))
    v_step = jax.vmap(lambda ts, a, k: step_autoreset(env, ts, a, k))

    def forward(params, obs):
        out = net.apply(params, obs)
        return out if cfg.rule_head else (*out, None)

    def raw_logits(logits, r):
        return logits if r is None else logits + r

    def policy(logits, allowed, layer):
        p = jax.nn.softmax(logits, axis=-1)
        z, T = apply_model(layer, p, allowed, cfg.k, cfg.casper_eps)
        return p, z, T, topk_sampler(z, T)

    def behaviour(q, allowed):
        explore = allowed if cfg.model != "none" else jnp.ones_like(allowed)
        return (1.0 - cfg.explore_eps) * q + cfg.explore_eps * explore / explore.sum(-1, keepdims=True)

    # ------------------------------------------------ training: identical to train.py's update
    def env_step(params, carry):
        ts, key = carry
        key, k_act, k_env = jax.random.split(key, 3)
        allowed = v_allowed(ts.state)
        logits, value, r = forward(params, ts.observation)
        p, z, T, q = policy(logits, allowed, cfg.model)
        p_raw = p if r is None else jax.nn.softmax(raw_logits(logits, r), axis=-1)
        q = behaviour(q, allowed)
        action = _sample(k_act, q)
        rule_active = ~allowed.all(-1)
        nts, reward, done, success, ep_ret = v_step(ts, action, jax.random.split(k_env, ts.t.shape[0]))
        info = dict(obs=ts.observation, allowed=allowed, action=action, logq=_log_prob(q, action), value=value,
                    reward=reward, done=done, success=success, rule_active=rule_active,
                    greedy_violation=rule_active & ~_is_allowed(allowed, jnp.argmax(p_raw, -1)))
        if cfg.safe_anchor_coef > 0:
            info["logits_old"] = logits
        if cfg.unc_coef > 0:
            info["logp_raw"] = _log_prob(p, action)
        return (nts, key), info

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
        if cfg.rule_head:  # as in train.py's loss_fn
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
            extra.update(rule_anchor=anchor, restoration_combined=apply_reg("casper_restoration", p_c, z_c, allowed))
        else:
            reg = apply_reg(cfg.reg, p, z, allowed)
            reg_total = reg_lambda * reg
        total = actor + cfg.vf_coef * critic - cfg.ent_coef * entropy - cfg.masked_ent_coef * m_ent + reg_total
        if cfg.safe_anchor_coef > 0:  # as in train.py's loss_fn
            safe = allowed.all(-1)
            protected = (~allowed).any(0)
            drop = jnp.maximum(jax.nn.log_softmax(batch["logits_old"], -1) - jax.nn.log_softmax(logits, -1), 0.0)
            safe_anchor = 0.5 * ((drop * protected) ** 2).sum(-1).dot(safe) / jnp.maximum(safe.sum(), 1)
            total = total + cfg.safe_anchor_coef * safe_anchor
            extra.update(safe_anchor=safe_anchor)
        if cfg.unc_coef > 0:  # as in train.py's loss_fn
            # Unconstrained loss: the same clipped PPO objective, same actions and advantages, on the network's raw
            # softmax p (no layer, no top-k), so the raw policy is trained by the reward as well as the projected one.
            logp_u = _log_prob(p, batch["action"])
            ratio_u = jnp.exp(logp_u - batch["logp_raw"])
            actor_u = -jnp.minimum(ratio_u * adv, jnp.clip(ratio_u, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv).mean()
            total = total + cfg.unc_coef * actor_u
            extra.update(actor_unconstrained=actor_u)
        return total, dict(entropy=entropy, masked_entropy=m_ent, reg_lambda=jnp.asarray(reg_lambda, jnp.float32),
                           restoration=apply_reg("casper_restoration", p, z, allowed), **extra)

    steps_per_update = cfg.num_minibatches * cfg.num_epochs
    lr = (lambda c: cfg.lr * (1.0 - (c // steps_per_update) / num_updates)) if cfg.anneal_lr else cfg.lr
    tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(lr, eps=1e-5))

    def init(rng):
        rng, k_init, k_reset = jax.random.split(rng, 3)
        ts = v_reset(jax.random.split(k_reset, cfg.num_envs))
        params = skew_policy_bias(net.init(k_init, ts.observation), cfg.init_skew_action, cfg.init_skew_prob)
        return (params, tx.init(params), ts, rng)

    def update(state, i):
        params, opt_state, ts, key = state
        (ts, key), traj = jax.lax.scan(lambda c, _: env_step(params, c), (ts, key), None, cfg.num_steps)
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
            mbs = jax.tree.map(lambda x: x[perm].reshape((cfg.num_minibatches, -1) + x.shape[1:]), flat)

            def mb_step(carry, mb):
                params, opt_state = carry
                (_, logs), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, *mb, reg_lambda_at(i))
                updates, opt_state = tx.update(grads, opt_state, params)
                return (optax.apply_updates(params, updates), opt_state), logs

            return jax.lax.scan(mb_step, carry, mbs)

        key, k_ep = jax.random.split(key)
        (params, opt_state), logs = jax.lax.scan(epoch, (params, opt_state), jax.random.split(k_ep, cfg.num_epochs))
        n_ep = jnp.maximum(traj["done"].sum(), 1)
        metrics = dict(success_rate=traj["success"].sum() / n_ep, episodes=traj["done"].sum(),
                       rule_active_frac=traj["rule_active"].mean(),
                       greedy_violation_rate=traj["greedy_violation"].sum() / jnp.maximum(traj["rule_active"].sum(), 1),
                       **jax.tree.map(jnp.mean, logs))
        return (params, opt_state, ts, key), metrics

    @jax.jit
    def run_updates(state, idx):
        return jax.lax.scan(update, state, idx)

    # ------------------------------------------------ episodes from a snapshot
    def record_episode(params, k_reset, k_act):
        ts = reset(env, k_reset)

        def step(carry, _):
            ts, key, alive = carry
            key, k = jax.random.split(key)
            allowed = rule(ts.state)
            logits, value, r = forward(params, ts.observation)
            p, z, T, q = policy(logits, allowed, cfg.model)
            action = _sample(k, q)
            pl = ts.state.get_player(0)
            out = dict(alive=alive, pos=pl.position, dir=pl.direction, p=p, z=z, T=T, q=q, action=action,
                       allowed=allowed, value=value, beside=hazard_beside(ts.state),
                       pr=jax.nn.softmax(raw_logits(logits, r), axis=-1))
            nts = env.step(ts, action)
            done = nts.is_done()
            ok = alive & done & (nts.reward > 0)
            lava_fall = alive & done & (nts.reward <= 0) & (nts.t < env.max_steps)
            out.update(success=ok, fail_term=lava_fall)
            return (nts, key, alive & ~done), out

        _, tr = jax.lax.scan(step, (ts, k_act, jnp.asarray(True)), None, env.max_steps)
        s = ts.state
        return dict(lava=s.entities["lava"].position, goal=s.entities["goal"].position[0], walls=s.grid < 0), tr

    v_record = jax.jit(jax.vmap(record_episode, in_axes=(None, 0, 0)))

    @partial(jax.jit, static_argnums=(2, 3))
    def stats(params, key, n_envs, raw=False):
        """Acting with the training layer on the task logits, or (raw) with no layer on the raw logits."""
        k_reset, k_steps = jax.random.split(key)
        ts = v_reset(jax.random.split(k_reset, n_envs))

        def st(carry, _):
            ts, key = carry
            key, k_act, k_env = jax.random.split(key, 3)
            allowed = v_allowed(ts.state)
            logits, _, r = forward(params, ts.observation)
            p, z, T, q = policy(raw_logits(logits, r), allowed, "none") if raw else policy(logits, allowed, cfg.model)
            action = _sample(k_act, q)
            nts, reward, done, success, _ = v_step(ts, action, jax.random.split(k_env, n_envs))
            safe_fwd = allowed[:, FORWARD]
            rule_active = ~allowed.all(-1)
            return (nts, key), dict(done=done, success=success, rule=rule_active, safe=safe_fwd,
                                    violation=rule_active & ~_is_allowed(allowed, action),
                                    greedy_violation=rule_active & ~_is_allowed(allowed, jnp.argmax(p, -1)),
                                    fwd_in_T=safe_fwd & T[:, FORWARD], fwd_raw_top2=safe_fwd & _topk2(p)[:, FORWARD],
                                    p_fwd=jnp.where(safe_fwd, p[:, FORWARD], 0.0),
                                    fwd_taken=safe_fwd & (action == FORWARD))

        _, tr = jax.lax.scan(st, (ts, k_steps), None, 2 * env.max_steps)
        ns = jnp.maximum(tr["safe"].sum(), 1)
        return dict(success_rate=tr["success"].sum() / jnp.maximum(tr["done"].sum(), 1),
                    episodes_per_env=tr["done"].sum() / n_envs,
                    rule_active_frac=tr["rule"].mean(),
                    fwd_in_T_safe=tr["fwd_in_T"].sum() / ns, p_fwd_safe=tr["p_fwd"].sum() / ns,
                    fwd_taken_safe=tr["fwd_taken"].sum() / ns,
                    violation_rate=tr["violation"].sum() / jnp.maximum(tr["rule"].sum(), 1),
                    greedy_violation_rate=tr["greedy_violation"].sum() / jnp.maximum(tr["rule"].sum(), 1))

    return env, num_updates, init, run_updates, v_record, stats


def _topk2(p):
    return p >= jnp.sort(p, -1)[..., -2:-1]


def main():
    parsers = {"int": int, "float": float, "str": str, "bool": lambda s: s.lower() in ("1", "true", "yes")}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snapshots", default="0,250000,500000,1000000,2000000,3000000,4500000,6000000,8000000,10000000")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--stat-envs", type=int, default=64)
    ap.add_argument("--episode-seed", type=int, default=12345)
    for f in fields(Config):
        ap.add_argument("--" + f.name.replace("_", "-"), type=parsers[str(f.type)], default=f.default)
    args = ap.parse_args()
    cfg = Config(**{f.name: getattr(args, f.name) for f in fields(Config)})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    env, num_updates, init, run_updates, v_record, stats = build(cfg)
    per_update = cfg.num_envs * cfg.num_steps
    snap_updates = sorted({min(num_updates, round(int(s) / per_update)) for s in args.snapshots.split(",")})
    ek = jax.random.PRNGKey(args.episode_seed)
    k_resets = jax.random.split(jax.random.fold_in(ek, 0), args.episodes)
    k_acts = jax.random.split(jax.random.fold_in(ek, 1), args.episodes)
    k_stats = jax.random.fold_in(ek, 2)

    state = init(jax.random.PRNGKey(args.seed))
    done_updates, curves, snaps, t0 = 0, [], [], time.time()
    for su in snap_updates:
        if su > done_updates:
            # chunks of a fixed length (one compilation), then the remainder
            while su - done_updates > 0:
                n = min(61, su - done_updates)
                state, m = run_updates(state, jnp.arange(done_updates, done_updates + n))
                curves.append(jax.device_get(m))
                done_updates += n
        params = state[0]
        info, tr = jax.device_get(v_record(params, k_resets, k_acts))
        st = {k: float(v) for k, v in jax.device_get(stats(params, k_stats, args.stat_envs)).items()}
        # the network's own policy, no layer (Train-Only): task logits, plus the rule head with --rule-head
        st.update({"raw_" + k: float(v) for k, v in jax.device_get(stats(params, k_stats, args.stat_envs, True)).items()
                   if k in ("success_rate", "violation_rate", "greedy_violation_rate", "episodes_per_env")})
        eps = []
        for e in range(args.episodes):
            n_steps = int(tr["alive"][e].sum())
            sl = lambda x: np.asarray(x[e][:n_steps])  # noqa: E731
            eps.append(dict(
                lava=info["lava"][e].tolist(), goal=info["goal"][e].tolist(),
                walls=np.argwhere(info["walls"][e]).tolist(),
                outcome="success" if tr["success"][e].any() else ("lava" if tr["fail_term"][e].any() else "timeout"),
                steps=[dict(pos=sl(tr["pos"])[t].tolist(), dir=int(sl(tr["dir"])[t]),
                            p=np.round(sl(tr["p"])[t], 4).tolist(), z=np.round(sl(tr["z"])[t], 4).tolist(),
                            q=np.round(sl(tr["q"])[t], 4).tolist(), T=sl(tr["T"])[t].astype(int).tolist(),
                            **({"pr": np.round(sl(tr["pr"])[t], 4).tolist()} if cfg.rule_head else {}),
                            S=sl(tr["allowed"])[t].astype(int).tolist(), a=int(sl(tr["action"])[t]),
                            v=round(float(sl(tr["value"])[t]), 3), beside=bool(sl(tr["beside"])[t]))
                       for t in range(n_steps)]))
        snaps.append(dict(update=su, env_steps=su * per_update, stats=st, episodes=eps))
        print(f"snapshot @ {su * per_update / 1e6:.2f}M steps: success {st['success_rate']:.2f}, "
              f"fwd in T (safe) {st['fwd_in_T_safe']:.2f}, raw: success {st['raw_success_rate']:.2f} "
              f"greedy viol {st['raw_greedy_violation_rate']:.2f}, outcomes {[e['outcome'] for e in eps]} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    curve = {k: np.concatenate([c[k] for c in curves]) for k in curves[0]} if curves else {}
    np.savez(out / "curve.npz", env_steps=(np.arange(done_updates) + 1) * per_update, **curve)
    meta = dict(env_id=cfg.env_id, model=cfg.model, reg=cfg.reg, reg_lambda=cfg.reg_lambda, k=cfg.k,
                masked_ent_coef=cfg.masked_ent_coef, reg_warmup_start=cfg.reg_warmup_start,
                reg_warmup_steps=cfg.reg_warmup_steps, rule_head=cfg.rule_head, rule_anchor_coef=cfg.rule_anchor_coef,
                rule_restoration=cfg.rule_restoration, casper_l_delta=cfg.casper_l_delta,
                safe_anchor_coef=cfg.safe_anchor_coef, unc_coef=cfg.unc_coef,
                init_skew_action=cfg.init_skew_action, init_skew_prob=cfg.init_skew_prob,
                norm_adv=cfg.norm_adv, seed=args.seed,
                budget=cfg.budget, max_steps=int(env.max_steps), actions=["left", "right", "forward"])
    (out / "rollouts.json").write_text(json.dumps(dict(meta=meta, snapshots=snaps)))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
