"""The Craftax-Classic task: the rules, the env wrapper, a tiny training run."""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("craftax")


def _import_task():
    """Import the task's modules. Other tasks (on the path for the other tests) have modules with the same
    names (env, train, network), so they are swapped out of sys.modules while importing, then restored."""
    names = ("env", "train", "network")
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tasks" / "craftax" / "classic"))
    try:
        import env
        import train
        return env, train
    finally:
        sys.path.pop(0)
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)


cx, cx_train = _import_task()
ENV = cx.make_env()
from craftax.craftax_classic.constants import BlockType  # noqa: E402


@pytest.fixture(scope="module")
def state():
    _, st = cx.reset_batch(ENV, jax.random.PRNGKey(0), 1)
    st = jax.tree.map(lambda x: x[0], st)
    g = st.game
    r, c = (int(v) for v in g.player_position)
    m = g.map.at[r - 2:r + 3, c - 2:c + 3].set(BlockType.GRASS.value)  # clear the surroundings
    no_mobs = lambda mobs: mobs.replace(mask=jnp.zeros_like(mobs.mask))  # noqa: E731
    g = g.replace(map=m, zombies=no_mobs(g.zombies), skeletons=no_mobs(g.skeletons), cows=no_mobs(g.cows),
                  player_energy=jnp.asarray(5, g.player_energy.dtype), is_sleeping=jnp.asarray(False))
    return st.replace(game=g)


def _with(state, **game):
    return state.replace(game=state.game.replace(**game))


def _zombie(state, offset):
    z = state.game.zombies
    pos = z.position.at[0].set(state.game.player_position + jnp.asarray(offset, z.position.dtype))
    return z.replace(position=pos, mask=z.mask.at[0].set(True))


def test_no_rule_in_a_quiet_place(state):
    assert np.asarray(cx.allowed_actions(state)).all()


def test_lava_rule(state):
    r, c = (int(v) for v in state.game.player_position)
    s = _with(state, map=state.game.map.at[r, c + 1].set(BlockType.LAVA.value))  # lava to the right
    allowed = np.asarray(cx.allowed_actions(s))
    assert not allowed[cx.RIGHT] and allowed.sum() == 16
    assert np.asarray(cx.allowed_actions(s, rule="sleep")).all()
    # walking into the lava ends the game
    _, st, _, done, _ = cx.step_batch(ENV, jax.tree.map(lambda x: x[None], s), jnp.array([cx.RIGHT]),
                                      jax.random.PRNGKey(1))
    assert bool(done[0])


def test_sleep_rule(state):
    s = _with(state, zombies=_zombie(state, (2, 3)))  # zombie in view (rows +-3, columns +-4)
    allowed = np.asarray(cx.allowed_actions(s))
    assert not allowed[cx.SLEEP] and allowed.sum() == 16
    assert np.asarray(cx.allowed_actions(s, rule="lava")).all()
    assert np.asarray(cx.allowed_actions(_with(state, zombies=_zombie(state, (0, 5))))).all()  # out of view
    assert np.asarray(cx.allowed_actions(_with(s, player_energy=jnp.asarray(9, s.game.player_energy.dtype)))).all()
    assert np.asarray(cx.allowed_actions(_with(s, is_sleeping=jnp.asarray(True)))).all()  # asleep: no rule


def test_step_batch_resets_finished_games():
    obs, st = cx.reset_batch(ENV, jax.random.PRNGKey(3), 4)
    assert obs.shape == (4, 1345)
    st = st.replace(game=st.game.replace(player_health=st.game.player_health.at[0].set(0)))  # env 0 is dead
    obs, st, _, done, info = cx.step_batch(ENV, st, jnp.zeros(4, jnp.int32), jax.random.PRNGKey(4), reset_ratio=4)
    assert np.asarray(done).tolist() == [True, False, False, False]
    assert int(st.length[0]) == 0 and int(st.game.timestep[0]) == 0 and np.asarray(st.length[1:]).tolist() == [1, 1, 1]


def test_tiny_run(tmp_path):
    cfg = cx_train.Config(model="casper_k", reg="casper_restoration", budget=1024, num_envs=8, num_steps=32,
                          hidden=64, curve_every=2, curve_envs=4, eval_envs=4, eval_max_steps=200)
    cx_train.run(cfg, np.arange(2), 2, tmp_path)
    d = np.load(tmp_path / "results.npz")
    assert d["env_steps"].tolist() == [256, 512, 768, 1024]
    for layer in cx_train.INFERENCE:
        assert d[f"eval/{layer}/episodes"].shape == (2,)
        if layer != "none":
            assert np.nan_to_num(d[f"eval/{layer}/violation_rate"]).max() == 0
    assert np.nan_to_num(d["curve/violation_rate"]).max() == 0
    assert np.isfinite(d["curve/actor"]).all()
