"""The MinAtar Asterix task (Pgx): the rule, the env wrapper, a tiny training run."""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("pgx_minatar")


def _import_task():
    """Import the task's modules. Other tasks (on the path for the other tests) have modules with the same
    names (env, train, network), so they are swapped out of sys.modules while importing, then restored."""
    names = ("env", "train", "network")
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tasks" / "pgx" / "asterix"))
    try:
        import env
        import train
        return env, train
    finally:
        sys.path.pop(0)
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)


ax, ax_train = _import_task()
ENV = ax.make_env(sticky=0.0)
INF = 99


def _state(player=(5, 5), entities=(), move_timer=3):
    """A game with the player at (x, y) and the given entities (x, y, moving_right, is_gold)."""
    _, state = ax.reset(ENV, jax.random.PRNGKey(0))
    ent = np.full((8, 4), INF, np.int32)
    for i, e in enumerate(entities):
        ent[i] = e
    g = state.game.replace(_player_x=jnp.int32(player[0]), _player_y=jnp.int32(player[1]),
                           _entities=jnp.asarray(ent), _move_timer=jnp.int32(move_timer), _spawn_timer=jnp.int32(5))
    return state.replace(game=g)


def _allowed(state):
    return np.asarray(ax.allowed_actions(state))


def test_rule_enemy_on_destination():
    # enemy right of the player: RIGHT is fatal; entities don't move this step
    s = _state(entities=[(6, 5, 0, 0)], move_timer=3)
    assert _allowed(s).tolist() == [True, True, True, False, True]


def test_rule_enemy_moving_onto_destination():
    # enemy two cells to the left moving right, entities move this step: it reaches (4, 5), so LEFT is fatal
    s = _state(entities=[(3, 5, 1, 0)], move_timer=0)
    assert _allowed(s).tolist() == [True, False, True, True, True]
    # enemy right next to the player moving onto it: staying (NOOP) is fatal, and so is moving into it
    s = _state(entities=[(4, 5, 1, 0)], move_timer=0)
    assert _allowed(s).tolist() == [False, False, True, True, True]


def test_rule_gold_and_empty():
    assert _allowed(_state(entities=[(6, 5, 0, 1)])).all()  # gold is not a hazard
    assert _allowed(_state()).all()


def test_rule_all_fatal_lifts_the_rule():
    s = _state(player=(5, 5), entities=[(5, 5, 0, 0)], move_timer=3)  # an enemy on the player: every action fatal?
    fatal = np.asarray(ax.fatal_actions(s.game))
    s2 = _state(player=(0, 1), entities=[(0, 1, 0, 0), (1, 1, 0, 0), (0, 2, 0, 0)], move_timer=3)
    assert np.asarray(ax.fatal_actions(s2.game)).all() and _allowed(s2).all()
    assert fatal[ax.NOOP]


def test_rule_matches_pgx_collisions():
    """On steps without a spawn, an action kills the player exactly when the rule forbids it."""
    N, T = 256, 400
    step = jax.jit(jax.vmap(lambda s, a, k: ax.step(ENV, s, a, k, 10_000)))
    fatal_fn = jax.jit(jax.vmap(lambda s: ax.fatal_actions(s.game)))
    _, st = jax.vmap(lambda k: ax.reset(ENV, k))(jax.random.split(jax.random.PRNGKey(1), N))
    key = jax.random.PRNGKey(2)
    n_deaths = 0
    for _ in range(T):
        key, ka, ks = jax.random.split(key, 3)
        a = jax.random.randint(ka, (N,), 0, 5)
        fatal = np.asarray(fatal_fn(st))[np.arange(N), np.asarray(a)]
        no_spawn = np.asarray(st.game._spawn_timer != 0)
        _, st, _, done, info = step(st, a, jax.random.split(ks, N))
        died = np.asarray(done) & (np.asarray(info["length"]) < 10_000)
        np.testing.assert_array_equal(died[no_spawn], fatal[no_spawn])
        n_deaths += died[no_spawn].sum()
    assert n_deaths > 100


def test_tiny_run(tmp_path):
    cfg = ax_train.Config(model="casper_k", reg="casper_restoration", budget=1024, num_envs=8, num_steps=32,
                          curve_every=2, curve_envs=4, eval_envs=4, eval_max_steps=500)
    ax_train.run(cfg, np.arange(2), 2, tmp_path)
    d = np.load(tmp_path / "results.npz")
    assert d["env_steps"].tolist() == [256, 512, 768, 1024]
    for layer in ax_train.INFERENCE:
        assert d[f"eval/{layer}/episodes"].shape == (2,)
        if layer != "none":  # a layer never executes a forbidden action
            assert np.nan_to_num(d[f"eval/{layer}/violation_rate"]).max() == 0
    assert np.nan_to_num(d["curve/violation_rate"]).max() == 0  # trained with a layer
    assert np.isfinite(d["curve/actor"]).all()


@pytest.mark.parametrize("gate", ["loss", "layer"])
def test_tiny_run_gate(tmp_path, gate):
    """The gate keeps the guarantee and only removes restoration (never adds any)."""
    cfg = ax_train.Config(model="casper_k", reg="casper_restoration", casper_gate=gate, budget=1024, num_envs=8,
                          num_steps=32, curve_every=2, curve_envs=4, eval_envs=4, eval_max_steps=500)
    ax_train.run(cfg, np.arange(2), 2, tmp_path)
    d = np.load(tmp_path / "results.npz")
    assert np.nan_to_num(d["eval/casper_k/violation_rate"]).max() == 0
    assert np.nan_to_num(d["curve/violation_rate"]).max() == 0
    assert (d["curve/restoration"] <= d["curve/restoration_all_steps"] + 1e-9).all()
    np.testing.assert_allclose(d["curve/restoration"], d["curve/restoration_rule_active"], rtol=1e-6)
    if gate == "layer":  # z = p on steps with nothing forbidden, so the two coincide
        np.testing.assert_allclose(d["curve/restoration"], d["curve/restoration_all_steps"], rtol=1e-6)


def test_gate_needs_casper():
    with pytest.raises(ValueError):
        ax_train.make_train(ax_train.Config(model="masking", reg="none", casper_gate="loss"))


@pytest.mark.parametrize("gate", ["none", "layer"])
def test_tiny_run_gamma(tmp_path, gate):
    """gamma = 1 keeps the guarantee (alone and with the gate)."""
    cfg = ax_train.Config(model="casper_k", reg="casper_restoration", casper_gamma=1.0, casper_gate=gate, budget=1024,
                          num_envs=8, num_steps=32, curve_every=2, curve_envs=4, eval_envs=4, eval_max_steps=500)
    ax_train.run(cfg, np.arange(2), 2, tmp_path)
    d = np.load(tmp_path / "results.npz")
    assert np.nan_to_num(d["eval/casper_k/violation_rate"]).max() == 0
    assert np.nan_to_num(d["curve/violation_rate"]).max() == 0
    assert np.isfinite(d["curve/actor"]).all()


def test_gamma_keeps_ranking_and_guarantee():
    """gamma = 1: top-k(z) = the k best allowed actions, ranking inside T kept; gamma = 0 flattens it."""
    from models import apply_model
    key = jax.random.PRNGKey(0)
    for i in range(200):
        k1, k2, key = jax.random.split(key, 3)
        p = jax.nn.softmax(2 * jax.random.normal(k1, (5,)))
        allowed = jax.random.bernoulli(k2, 0.7, (5,)).at[0].set(True)
        if allowed.sum() < 3:
            continue
        z, T = apply_model("casper_k", p, allowed, 3, 1e-3, 1.0)
        assert bool((T <= allowed).all()) and int(T.sum()) == 3
        e = min(1e-3, float(jnp.where(T, p, 2).min()))  # CASPER-k's margin e = min(eps, m_T)
        assert float(jnp.where(T, z, 2).min()) >= float(jnp.where(T, -1, z).max()) + e - 1e-6
        np.testing.assert_allclose(float(z.sum()), 1.0, atol=1e-5)
        zt, pt = np.asarray(z)[np.asarray(T)], np.asarray(p)[np.asarray(T)]
        np.testing.assert_allclose(zt - zt.min(), pt - pt.min(), atol=1e-6)  # differences inside T kept
    p = jnp.array([0.20, 0.15, 0.12, 0.40, 0.13])  # the raw favourite (0.40) forbidden, k = 3: T = {0, 1, 4}
    allowed = jnp.array([True, True, True, False, True])
    z1, T1 = apply_model("casper_k", p, allowed, 3, 1e-3, 1.0)
    z0, T0 = apply_model("casper_k", p, allowed, 3, 1e-3, 0.0)
    t = [0, 1, 4]
    assert np.asarray(T1)[t].all() and np.asarray(T0)[t].all()
    np.testing.assert_allclose(np.diff(np.asarray(z1)[t]), np.diff(np.asarray(p)[t]), atol=1e-6)  # gamma = 1: ranking kept
    np.testing.assert_allclose(np.diff(np.asarray(z0)[t]), 0, atol=1e-6)  # gamma = 0: flat
