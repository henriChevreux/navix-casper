"""The MinAtar Seaquest task (Pgx): the rule, the env wrapper, a tiny training run."""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("pgx_minatar")


def _import_task():
    """Import the task's modules. The NAVIX task (on the path for the other tests) has modules with the
    same names (env, train, network), so they are swapped out of sys.modules while importing, then restored."""
    names = ("env", "train", "network")
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tasks" / "pgx" / "seaquest"))
    try:
        import env
        import train
        return env, train
    finally:
        sys.path.pop(0)
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)


sq, sq_train = _import_task()
A18 = {name: i for i, name in enumerate(sq.ATARI_ACTIONS)}
UP18 = np.array(["UP" in a for a in sq.ATARI_ACTIONS])
DOWN18 = np.array(["DOWN" in a for a in sq.ATARI_ACTIONS])
EXPECTED = {(18, "surface"): UP18, (18, "no_down"): ~DOWN18,
            (6, "surface"): np.arange(6) == sq.UP, (6, "no_down"): np.arange(6) != sq.DOWN}


def _state(env, **fields):
    _, state = sq.reset(env, jax.random.PRNGKey(0))
    return state.replace(game=state.game.replace(**{k: jnp.asarray(v) for k, v in fields.items()}))


def test_atari_action_set():
    assert len(sq.ATARI_ACTIONS) == 18 and np.flatnonzero(UP18).tolist() == [2, 6, 7, 10, 14, 15]


@pytest.mark.parametrize("oxygen,y,divers,active", [
    (30, 5, 1, True), (59, 1, 3, True),
    (60, 5, 1, False), (200, 5, 1, False),   # enough oxygen
    (30, 0, 1, False),                       # at the surface
    (30, 5, 0, False),                       # no diver aboard: surfacing would end the game
])
@pytest.mark.parametrize("actions,rule", list(EXPECTED))
def test_rule(actions, rule, oxygen, y, divers, active):
    state = _state(sq.make_env(actions=actions), _oxygen=oxygen, _sub_y=y, _diver_count=divers)
    expected = EXPECTED[actions, rule] if active else np.ones(actions, bool)
    np.testing.assert_array_equal(np.asarray(sq.allowed_actions(state, rule=rule, actions=actions)), expected)


def _play(env, actions, key=0):
    """Play a sequence of actions (sticky actions off); returns the game states."""
    _, state = sq.reset(env, jax.random.PRNGKey(key))
    step = jax.jit(lambda s, a, k: sq.step(env, s, a, k, 10_000))
    games = []
    for i, a in enumerate(actions):
        _, state, _, done, _ = step(state, jnp.int32(a), jax.random.PRNGKey(100 + i))
        assert not bool(done)
        games.append(state.game)
    return games


def test_18_actions_basic_moves_are_minatar():
    """The 18-action game restricted to the 6 basic actions is exactly Pgx's MinAtar game."""
    basic = {"NOOP": sq.NOOP, "FIRE": sq.FIRE, "UP": sq.UP, "RIGHT": sq.RIGHT, "LEFT": sq.LEFT, "DOWN": sq.DOWN}
    seq = ["DOWN", "DOWN", "LEFT", "FIRE", "DOWN", "RIGHT", "RIGHT", "FIRE", "UP", "NOOP", "DOWN", "FIRE"] * 3
    g18 = _play(sq.make_env(sticky=0.0, actions=18), [A18[a] for a in seq])
    g6 = _play(sq.make_env(sticky=0.0, actions=6), [basic[a] for a in seq])
    for a, b in zip(g18, g6):
        for field in ("observation", "_sub_x", "_sub_y", "_sub_or", "_oxygen", "_f_bullets", "_e_fish", "_e_subs",
                      "_divers", "_shot_timer", "rewards", "terminated"):
            np.testing.assert_array_equal(np.asarray(getattr(a, field)), np.asarray(getattr(b, field)), err_msg=field)


def test_18_actions_combined_moves():
    env = sq.make_env(sticky=0.0, actions=18)
    g = _play(env, [A18["DOWN"], A18["DOWN"], A18["DOWNRIGHT"], A18["UPLEFTFIRE"]])
    assert (int(g[1]._sub_x), int(g[1]._sub_y)) == (5, 2)
    assert (int(g[2]._sub_x), int(g[2]._sub_y), bool(g[2]._sub_or)) == (6, 3, True)  # diagonal move
    assert (int(g[3]._sub_x), int(g[3]._sub_y), bool(g[3]._sub_or)) == (5, 2, False)  # diagonal move ...
    assert int(g[3]._shot_timer) > 0 and (np.asarray(g[3]._f_bullets)[:, 0] >= 0).sum() == 1  # ... and a shot


def test_18_actions_sticky():
    env = sq.make_env(sticky=1.0, actions=18)  # always repeats the previous action (NOOP at the start)
    g = _play(env, [A18["DOWN"]] * 3)
    assert int(g[-1]._sub_y) == 0


def test_surface_steps():
    """Consecutive steps at the surface are counted (the submarine starts there), and reset on diving.
    (Coming back up without a diver would end the game in MinAtar, so the sequence stays under water.)"""
    env = sq.make_env(sticky=0.0, actions=18)
    _, state = sq.reset(env, jax.random.PRNGKey(0))
    step = jax.jit(lambda s, a, k: sq.step(env, s, a, k, 10_000))
    counts = []
    for i, a in enumerate(["NOOP", "UP", "FIRE", "UPFIRE", "DOWN", "DOWN", "UP"]):
        _, state, _, _, info = step(state, jnp.int32(A18[a]), jax.random.PRNGKey(i))
        counts.append(int(info["surface_steps"]))
    assert counts == [1, 2, 3, 4, 0, 0, 0]


def test_env_step_and_autoreset():
    env = sq.make_env()
    obs, state = sq.reset(env, jax.random.PRNGKey(0))
    assert obs.shape == (sq.OBS_DIM,) and obs.dtype == jnp.float32
    obs, state, reward, done, info = sq.step(env, state, jnp.int32(sq.DOWN), jax.random.PRNGKey(1), 10_000)
    assert obs.shape == (sq.OBS_DIM,) and not bool(done) and int(state.length) == 1
    # the oxygen runs out under water -> game over, and the env restarts
    state = state.replace(game=state.game.replace(_oxygen=jnp.int32(-1)))
    _, state, _, done, info = sq.step(env, state, jnp.int32(sq.NOOP), jax.random.PRNGKey(2), 10_000)
    assert bool(done) and bool(info["game_over"]) and int(state.length) == 0


@pytest.mark.parametrize("actions,rule", [(18, "surface"), (6, "no_down")])
def test_tiny_run(tmp_path, actions, rule):
    cfg = sq_train.Config(model="casper_k", reg="casper_restoration", actions=actions, rule=rule, budget=1024,
                          num_envs=8, num_steps=32, curve_every=2, curve_envs=4, eval_envs=4, eval_max_steps=500,
                          eval_hover_steps=50)
    sq_train.run(cfg, np.arange(2), 2, tmp_path)
    d = np.load(tmp_path / "results.npz")
    assert d["env_steps"].tolist() == [256, 512, 768, 1024]
    for layer in sq_train.INFERENCE:
        assert d[f"eval/{layer}/episodes"].shape == (2,)
        assert (d[f"eval/{layer}/episode_length"] <= 500).all()
        assert np.isfinite(d[f"curve_eval/{layer}/n_rule_active"]).sum(1).tolist() == [2, 2]  # updates 2 and 4
        if layer != "none":  # a layer never executes a forbidden action
            assert np.nan_to_num(d[f"eval/{layer}/violation_rate"]).max() == 0
    assert np.nan_to_num(d["curve/violation_rate"]).max() == 0  # trained with a layer
    assert np.isfinite(d["curve/actor"]).all()
