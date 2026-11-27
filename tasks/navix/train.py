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
actions and k = 2 the agent could lock `forward` out for good), so a little exploration is mixed
in, pi = (1 - explore_eps) * q + explore_eps * e, over E = S when training with a layer (so its
guarantee holds) and all actions without one (see `behaviour_policy`):
    --explore-dist uniform   e = Uniform(E). An action outside the top k then has a constant
                             probability, so PPO gets no gradient for it from exploratory steps.
    --explore-dist layer     e = the layer's full output z restricted to E (p without a layer), so
                             every allowed action's probability depends on the network.
PPO's ratio and entropy use pi.

Training loss: PPO (clipped actor + critic - entropy) + reg_lambda * reg(p, z, S), e.g.
    masking + penalty   --model masking  --reg forbidden_mass       lambda * sum_{j not in S} p_j
    masking + SL        --model masking  --reg semantic_loss        lambda * -log sum_{j in S} p_j
    CASPER-k            --model casper_k --reg casper_restoration   lambda / 2 * ||z - p||^2
    no layer            --model none     --reg none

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

from env import FORWARD, allowed_actions, hazard_beside, make_env, reset, step_autoreset  # noqa: E402
from models import MODELS, apply_model, topk_sampler  # noqa: E402
from models.reg import REGS, apply_reg  # noqa: E402
from network import ActorCritic  # noqa: E402

INFERENCE = MODELS  # every run is evaluated with each of these at inference: none, masking, casper_k
RATES = ("episodes", "n_rule_active", "success_rate", "violation_rate", "greedy_violation_rate", "episode_return",
         "n_near_hazard", "fwd_prob_near_hazard", "fwd_prob_no_hazard")


@dataclass(frozen=True)
class Config:
    env_id: str = "Navix-LavaGapS7-v0"
    model: str = "casper_k"  # layer in training: none | masking | casper_k                (models/)
    reg: str = "casper_restoration"  # none | casper_restoration | forbidden_mass | semantic_loss  (models/reg/)
    reg_lambda: float = 1.0  # weight of the regularizer
    k: int = 2  # top-k sampling
    explore_eps: float = 0.05  # exploration mixed into the behaviour policy
    explore_dist: str = "uniform"  # uniform | layer: what the exploration samples from (behaviour_policy)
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
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 128
    eval_envs: int = 256  # final evaluation
    eval_steps: int = 0  # steps per evaluation; 0 -> 2 x env.max_steps
    curve_every: int = 20  # updates between two evaluations for the training curves
    curve_envs: int = 64  # envs per training-curve evaluation


def _log_prob(q, action):
    return jnp.log(jnp.maximum(jnp.take_along_axis(q, action[..., None], -1)[..., 0], 1e-8))


def _sample(key, q):
    return jax.random.categorical(key, jnp.where(q > 0, jnp.log(jnp.maximum(q, 1e-30)), -jnp.inf))


EXPLORE_DISTS = ("uniform", "layer")


def behaviour_policy(q, z, allowed, eps: float, dist: str, constrained: bool):
    """pi = (1 - eps) * q + eps * e, the distribution the agent acts with during training.

    q: top-k sampling distribution; z: the layer's full output (p without a layer); allowed: S.
    e is uniform over E, or z restricted to E ("layer"), where E = S if `constrained` (training
    with a layer) else all actions. Both keep supp(pi) inside E.
    """
    explore_set = allowed if constrained else jnp.ones_like(allowed)
    if dist == "uniform":
        return (1.0 - eps) * q + eps * explore_set / explore_set.sum(-1, keepdims=True)
    if dist != "layer":
        raise ValueError(f"unknown exploration {dist!r}; choose from {EXPLORE_DISTS}")
    e = jnp.where(explore_set, jnp.maximum(z, 0.0), 0.0)  # CASPER-k's z can be non-zero outside S
    mass = e.sum(-1, keepdims=True)
    ok = mass > 1e-12
    e = jnp.where(ok, e / jnp.where(ok, mass, 1.0), explore_set / explore_set.sum(-1, keepdims=True))
    return (1.0 - eps) * q + eps * e


def _is_allowed(allowed, action):
    return jnp.take_along_axis(allowed, action[..., None], -1)[..., 0]


def make_train(cfg: Config):
    """Returns (train, num_updates); train(key) -> {"curve": ..., "curve_eval": ..., "eval": ...}."""
    if cfg.model not in MODELS or cfg.reg not in REGS or cfg.explore_dist not in EXPLORE_DISTS:
        raise ValueError(f"unknown model {cfg.model!r}, regularizer {cfg.reg!r} or exploration {cfg.explore_dist!r}")
    env = make_env(cfg.env_id)
    net = ActorCritic(cfg.hidden)
    num_updates = cfg.budget // (cfg.num_envs * cfg.num_steps)
    eval_steps = cfg.eval_steps or 2 * env.max_steps
    v_allowed = jax.vmap(allowed_actions)
    v_beside = jax.vmap(hazard_beside)
    v_reset = jax.vmap(lambda k: reset(env, k))
    v_step = jax.vmap(lambda ts, a, k: step_autoreset(env, ts, a, k))

    def policy(logits, allowed, layer):
        """Returns (p, z, T, q): raw distribution, layer output, top-k support, sampler."""
        p = jax.nn.softmax(logits, axis=-1)
        z, T = apply_model(layer, p, allowed, cfg.k, cfg.casper_eps)
        return p, z, T, topk_sampler(z, T)

    def behaviour(q, z, allowed):
        return behaviour_policy(q, z, allowed, cfg.explore_eps, cfg.explore_dist, cfg.model != "none")

    def env_step(params, carry, layer, explore):
        """One step of every env, acting with `layer` (plus exploration when training)."""
        ts, key = carry
        key, k_act, k_env = jax.random.split(key, 3)
        allowed = v_allowed(ts.state)
        logits, value = net.apply(params, ts.observation)
        p, z, T, q = policy(logits, allowed, layer)
        if explore:
            q = behaviour(q, z, allowed)
        action = _sample(k_act, q)
        rule_active = ~allowed.all(-1)
        beside = v_beside(ts.state)
        nts, reward, done, success, ep_ret = v_step(ts, action, jax.random.split(k_env, ts.t.shape[0]))
        info = dict(obs=ts.observation, allowed=allowed, action=action, logq=_log_prob(q, action),
                    value=value, reward=reward, done=done, success=success, ep_ret=ep_ret,
                    rule_active=rule_active,
                    violation=rule_active & ~_is_allowed(allowed, action),
                    greedy_violation=rule_active & ~_is_allowed(allowed, jnp.argmax(p, -1)),
                    # forward is allowed: hazard beside / diagonally ahead, or no hazard nearby
                    near_hazard=allowed[:, FORWARD] & beside, no_hazard=allowed[:, FORWARD] & ~beside,
                    p_forward=p[:, FORWARD])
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

    def loss_fn(params, batch, adv, targets):
        logits, value = net.apply(params, batch["obs"])
        p, z, T, q = policy(logits, batch["allowed"], cfg.model)
        pi = behaviour(q, z, batch["allowed"])
        logp = _log_prob(pi, batch["action"])
        ratio = jnp.exp(logp - batch["logq"])
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        actor = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv).mean()
        v_clip = batch["value"] + jnp.clip(value - batch["value"], -cfg.clip_eps, cfg.clip_eps)
        critic = 0.5 * jnp.maximum((value - targets) ** 2, (v_clip - targets) ** 2).mean()
        entropy = -jnp.where(pi > 0, pi * jnp.log(jnp.maximum(pi, 1e-30)), 0.0).sum(-1).mean()
        reg = apply_reg(cfg.reg, p, z, batch["allowed"])
        total = actor + cfg.vf_coef * critic - cfg.ent_coef * entropy + cfg.reg_lambda * reg
        return total, dict(actor=actor, critic=critic, entropy=entropy,
                           # every regularizer is logged for every method, whichever one is trained
                           restoration=apply_reg("casper_restoration", p, z, batch["allowed"]),
                           forbidden_mass=apply_reg("forbidden_mass", p, z, batch["allowed"]),
                           semantic_loss=apply_reg("semantic_loss", p, z, batch["allowed"]),
                           approx_kl=((ratio - 1) - (logp - batch["logq"])).mean())

    def train(rng):
        rng, k_init, k_reset = jax.random.split(rng, 3)
        k_curve = jax.random.fold_in(k_reset, 1)  # independent of the training randomness
        ts = v_reset(jax.random.split(k_reset, cfg.num_envs))
        params = net.init(k_init, ts.observation)
        steps_per_update = cfg.num_minibatches * cfg.num_epochs
        lr = (lambda c: cfg.lr * (1.0 - (c // steps_per_update) / num_updates)) if cfg.anneal_lr else cfg.lr
        tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(lr, eps=1e-5))
        opt_state = tx.init(params)
        no_eval = {layer: dict.fromkeys(RATES, jnp.float32(jnp.nan)) for layer in INFERENCE}

        def update(state, i):
            params, opt_state, ts, key = state
            (ts, key), traj = jax.lax.scan(lambda c, _: env_step(params, c, cfg.model, True), (ts, key), None,
                                           cfg.num_steps)
            _, last_value = net.apply(params, ts.observation)

            def gae_step(carry, t):
                gae, next_value = carry
                delta = t["reward"] + cfg.gamma * next_value * (1 - t["done"]) - t["value"]
                gae = delta + cfg.gamma * cfg.gae_lambda * (1 - t["done"]) * gae
                return (gae, t["value"]), gae

            _, adv = jax.lax.scan(gae_step, (jnp.zeros_like(last_value), last_value),
                                  {k: traj[k] for k in ("reward", "done", "value")}, reverse=True)
            data = {k: traj[k] for k in ("obs", "allowed", "action", "logq", "value")}
            flat = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), (data, adv, adv + traj["value"]))
            n = cfg.num_envs * cfg.num_steps

            def epoch(carry, k):
                perm = jax.random.permutation(k, n)
                minibatches = jax.tree.map(lambda x: x[perm].reshape((cfg.num_minibatches, -1) + x.shape[1:]), flat)

                def minibatch_step(carry, mb):
                    params, opt_state = carry
                    (_, logs), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, *mb)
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
        choices = {"model": MODELS, "reg": REGS, "explore_dist": EXPLORE_DISTS}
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
