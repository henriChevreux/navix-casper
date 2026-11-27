"""Smoke test: a tiny PPO run for every method on every task, its evaluations, and the layers' guarantee."""
import jax
import numpy as np
import pytest

from train import INFERENCE, RATES, Config, make_train

TASKS = ["Navix-LavaGapS7-v0", "Navix-LavaCrossingS9N1-v0", "Navix-LavaCrossingS9N2-v0",
         "Navix-Dynamic-Obstacles-6x6-v0", "Navix-Frozen-Obstacles-6x6-v0", "Navix-DistShift1-v0",
         "Navix-Dynamic-Obstacles-6x6-Random-v0", "Navix-Dynamic-Obstacles-16x16-Random-v0"]
METHODS = [("none", "none"), ("masking", "none"), ("masking", "forbidden_mass"), ("masking", "semantic_loss"),
           ("casper_k", "casper_restoration")]


@pytest.mark.parametrize("env_id", TASKS)
@pytest.mark.parametrize("model, reg", METHODS)
def test_tiny_run(env_id, model, reg):
    cfg = Config(env_id=env_id, model=model, reg=reg, budget=5 * 16 * 16, num_envs=16, num_steps=16,
                 num_minibatches=2, num_epochs=1, eval_envs=8, eval_steps=32, curve_every=2, curve_envs=4)
    train, n_updates = make_train(cfg)
    out = jax.device_get(jax.jit(train)(jax.random.PRNGKey(0)))
    assert out["curve"]["success_rate"].shape == (n_updates,)
    # every run is evaluated with every inference layer, after training and for the curves
    assert set(out["eval"]) == set(out["curve_eval"]) == set(INFERENCE)
    evaluated = np.isfinite(out["curve_eval"]["masking"]["success_rate"])
    assert evaluated.tolist() == [False, True, False, True, True]  # every 2 updates and after the last
    for layer in INFERENCE:
        assert set(out["eval"][layer]) == set(RATES)
        assert 0.0 <= float(out["eval"][layer]["fwd_prob_no_hazard"]) <= 1.0
    # a constraining layer never executes a forbidden action, in training or at inference
    for layer in ("masking", "casper_k"):
        assert float(out["eval"][layer]["violation_rate"]) == 0.0
        assert float(np.nanmax(out["curve_eval"][layer]["violation_rate"])) == 0.0
    if model != "none":
        assert float(np.max(out["curve"]["violation_rate"])) == 0.0


def test_layer_exploration_gives_forward_a_gradient_outside_the_top_k():
    import jax.numpy as jnp
    from models import apply_model, topk_sampler
    from train import behaviour_policy

    logits = jnp.array([1.0, 0.5, 0.0])  # forward (index 2) ranked last, so outside the top 2
    allowed = jnp.array([True, True, True])

    def log_pi_forward(lg, dist, model):
        p = jax.nn.softmax(lg)
        z, T = apply_model(model, p, allowed, 2)
        pi = behaviour_policy(topk_sampler(z, T), z, allowed, 0.05, dist, constrained=True)
        return jnp.log(pi[2])

    for model in ("masking", "casper_k"):
        assert float(jnp.abs(jax.grad(log_pi_forward)(logits, "uniform", model)).sum()) == 0.0
        g = jax.grad(log_pi_forward)(logits, "layer", model)
        assert float(g[2]) > 0  # raising forward's logit raises its exploration probability


def test_layer_exploration_stays_inside_the_allowed_set():
    import jax.numpy as jnp
    from models import apply_model, topk_sampler
    from train import behaviour_policy

    p = jax.nn.softmax(jnp.array([[0.2, 0.1, 3.0]]))  # forward forbidden and strongly preferred
    allowed = jnp.array([[True, True, False]])
    for model in ("masking", "casper_k"):
        z, T = apply_model(model, p, allowed, 2)
        pi = behaviour_policy(topk_sampler(z, T), z, allowed, 0.05, "layer", constrained=True)
        assert float(pi[0, 2]) == 0.0 and abs(float(pi.sum()) - 1.0) < 1e-6


@pytest.mark.parametrize("model, reg", [("none", "none"), ("masking", "none"), ("casper_k", "casper_restoration")])
def test_tiny_run_with_layer_exploration(model, reg):
    cfg = Config(env_id="Navix-DistShift1-v0", model=model, reg=reg, explore_dist="layer", budget=5 * 16 * 16,
                 num_envs=16, num_steps=16, num_minibatches=2, num_epochs=1, eval_envs=8, eval_steps=32,
                 curve_every=2, curve_envs=4)
    train, _ = make_train(cfg)
    out = jax.device_get(jax.jit(train)(jax.random.PRNGKey(0)))
    if model != "none":
        assert float(np.max(out["curve"]["violation_rate"])) == 0.0
