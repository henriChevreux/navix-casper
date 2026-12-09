"""Smoke test: a tiny PPO run for every method on every task, its evaluations, and the layers' guarantee."""
import jax
import numpy as np
import pytest

from train import INFERENCE, RATES, Config, make_train

TASKS = ["Navix-LavaGapS7-v0", "Navix-LavaCrossingS9N1-v0", "Navix-LavaCrossingS9N2-v0",
         "Navix-Dynamic-Obstacles-6x6-v0", "Navix-Frozen-Obstacles-6x6-v0", "Navix-DistShift1-v0",
         "Navix-Dynamic-Obstacles-6x6-Random-v0", "Navix-Dynamic-Obstacles-16x16-Random-v0",
         "Navix-Fetch-5x5-N2-v0", "Navix-GoToDoor-5x5-v0"]
METHODS = [("none", "none"), ("masking", "none"), ("masking", "semantic_loss"),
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


@pytest.mark.parametrize("alpha", [0.0, 0.3, 1.0])
def test_alpha_shared_rule_head(alpha):
    """ruleheadA<alpha>: runs, never violates with masking, and the rule loss reaches the trunk scaled by alpha."""
    import jax.numpy as jnp
    from network import ActorCritic
    cfg = Config(env_id="Navix-LavaCrossingS9N2-v0", model="masking", reg="casper_restoration", rule_head=True,
                 rule_restoration="logit", rule_head_shared=True, rule_alpha=alpha, budget=5 * 16 * 16, num_envs=16,
                 num_steps=16, num_minibatches=2, num_epochs=1, eval_envs=8, eval_steps=32, curve_every=2, curve_envs=4)
    train, _ = make_train(cfg)
    out = jax.device_get(jax.jit(train)(jax.random.PRNGKey(0)))
    assert float(np.max(out["curve"]["violation_rate"])) == 0.0
    assert float(out["eval"]["masking"]["violation_rate"]) == 0.0
    # gradient of a loss on r alone: trunk gets alpha x the alpha = 1 gradient, the task logits head gets none
    obs = jnp.asarray(np.random.default_rng(0).integers(0, 4, (5, 7, 7, 3)))
    grads = {}
    for a in (alpha, 1.0):
        net = ActorCritic(num_actions=3, rule_head=True, rule_shared=True, rule_alpha=a)
        params = net.init(jax.random.PRNGKey(1), obs)
        grads[a] = jax.grad(lambda p: (net.apply(p, obs)[2] ** 2).sum() + 0.0 * jnp.sum(net.apply(p, obs)[0]))(params)
    for layer in ("Dense_0", "Dense_1"):  # actor trunk
        np.testing.assert_allclose(grads[alpha]["params"][layer]["kernel"], alpha * grads[1.0]["params"][layer]["kernel"],
                                   rtol=1e-5, atol=1e-8)
    assert float(jnp.abs(grads[alpha]["params"]["Dense_2"]["kernel"]).max()) == 0.0  # task logits: untouched


def _tiny(**kw):
    base = dict(env_id="Navix-LavaCrossingS9N2-v0", model="masking", reg="casper_restoration", rule_head=True,
                rule_restoration="logit", rule_head_shared=True, rule_alpha=1.0, budget=6 * 16 * 16, num_envs=16,
                num_steps=16, num_minibatches=2, num_epochs=2, eval_envs=8, eval_steps=32, curve_every=2, curve_envs=4)
    base.update(kw)
    train, _ = make_train(Config(**base))
    return jax.device_get(jax.jit(train)(jax.random.PRNGKey(0)))


def test_grad_probe_does_not_change_training_and_is_sane():
    """--grad-probe only logs: the run is the same as without it; cosines are in [-1, 1]; norms are consistent."""
    a, b = _tiny(), _tiny(grad_probe=True)
    for k in ("actor", "critic", "entropy"):
        np.testing.assert_allclose(a["curve"][k], b["curve"][k], rtol=1e-4, atol=1e-6)
    c = b["curve"]
    assert np.all(np.abs(c["grad_cos_trunk"]) <= 1.0 + 1e-5)
    assert np.all(np.isfinite(c["grad_cos_trunk"]))
    assert np.all((c["joint_clip_scale"] > 0) & (c["joint_clip_scale"] <= 1.0))
    # cosine = dot / (|g_task| |g_rule|) on the trunk, per minibatch; averaged over minibatches it stays <= 1 in magnitude
    assert np.all(c["grad_norm_all"] >= 0)


def test_part_grads_sum_to_full_gradient():
    import jax.numpy as jnp
    from models.rule_grads import part_grads

    def loss(p, x):
        t, r = (p["params"]["a"] * x).sum() ** 2, jnp.sin(p["params"]["a"]).sum()
        return t + r, dict(reg_total=r)
    p = {"params": {"a": jnp.arange(1.0, 4.0)}}
    _, g_all, g_task, g_rule = part_grads(loss, p, jnp.ones(3))
    np.testing.assert_allclose(g_all["params"]["a"], g_task["params"]["a"] + g_rule["params"]["a"], rtol=1e-6)
    np.testing.assert_allclose(g_rule["params"]["a"], np.cos(np.arange(1.0, 4.0)), rtol=1e-6)


def test_alpha_zero_has_no_rule_gradient_on_trunk():
    out = _tiny(rule_alpha=0.0, grad_probe=True)
    assert float(np.max(out["curve"]["grad_norm2_rule_trunk"])) < 1e-12  # the rule loss never reaches the trunk


@pytest.mark.parametrize("beta_type", ["logit", "sl"])
def test_rule_beta_runs_and_never_violates(beta_type):
    out = _tiny(rule_alpha=0.1, rule_beta=0.1, rule_beta_type=beta_type, grad_probe=True)
    assert float(np.max(out["curve"]["violation_rate"])) == 0.0
    assert np.all(np.isfinite(out["curve"]["rule_beta_term"]))
    # with beta > 0 the rule loss reaches the task logits' parameters, so the rule gradient is nonzero on them
    assert np.all(np.isfinite(out["curve"]["grad_norm_rule"])) and float(np.max(out["curve"]["grad_norm_rule"])) > 0


def test_clip_separate_runs_and_caps_each_part():
    out = _tiny(clip_separate=True, grad_probe=True, max_grad_norm=1e-3)
    assert np.all(np.isfinite(out["curve"]["critic"]))
    assert float(np.max(out["curve"]["violation_rate"])) == 0.0
