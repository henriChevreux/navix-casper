"""The JAXtari Seaquest task: the rule, the env wrapper, a tiny training run."""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("jaxtari")


def _import_task():
    """Import the task's modules. The NAVIX task (on the path for the other tests) has modules with the
    same names (env, train, network), so they are swapped out of sys.modules while importing, then restored."""
    names = ("env", "train", "network")
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tasks" / "jaxtari" / "seaquest"))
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

try:
    ENV = sq.make_env()
except RuntimeError as e:  # JAXtari's sprite assets are not installed (python -m jaxtari.install_sprites)
    pytest.skip(f"JAXtari Seaquest unavailable: {e}", allow_module_level=True)

UP = np.zeros(18, bool)
UP[[2, 6, 7, 10, 14, 15]] = True


def _with_game(state, **fields):
    """The wrapped state with some fields of the Seaquest state replaced."""
    g = sq.game_state(state).replace(**{k: jnp.asarray(v) for k, v in fields.items()})
    oc = state.atari_state.replace(atari_state=state.atari_state.atari_state.replace(env_state=g))
    return state.replace(atari_state=oc)


@pytest.mark.parametrize("oxygen,y,death,active", [
    (10, 100, 0, True), (19, 47, 0, True),
    (20, 100, 0, False), (64, 100, 0, False),   # enough oxygen
    (10, 46, 0, False),                         # at the surface: the oxygen refills after a respawn
    (0, 100, 0, False),                         # oxygen ran out
    (10, 100, 60, False), (10, 100, -100, False),  # death / surfacing animation
])
def test_rule(oxygen, y, death, active):
    _, state = ENV.reset(jax.random.PRNGKey(0))
    state = _with_game(state, oxygen=oxygen, player_y=y, death_counter=death)
    np.testing.assert_array_equal(np.asarray(sq.allowed_actions(state)), UP if active else np.ones(18, bool))


def test_env_step():
    obs, state = sq.reset(ENV, jax.random.PRNGKey(0))
    assert obs.shape == (1136,) and obs.dtype == jnp.float32 and 0 <= float(obs.min()) <= float(obs.max()) <= 1
    obs, state, reward, done, info = sq.step(ENV, state, jnp.int32(5))
    assert obs.shape == (1136,) and set(info) == {"game_over", "score", "length"}


def test_tiny_run(tmp_path):
    cfg = sq_train.Config(model="casper_k", reg="casper_restoration", budget=512, num_envs=4, num_steps=32,
                          curve_every=2, curve_envs=2, eval_envs=2, eval_max_steps=100)
    sq_train.run(cfg, np.arange(2), 2, tmp_path)
    d = np.load(tmp_path / "results.npz")
    assert d["env_steps"].tolist() == [128, 256, 384, 512]
    for layer in sq_train.INFERENCE:
        assert d[f"eval/{layer}/episodes"].shape == (2,)
        assert np.isfinite(d[f"curve_eval/{layer}/n_rule_active"]).sum(1).tolist() == [2, 2]  # updates 2 and 4
        if layer != "none":  # a layer never executes a forbidden action
            assert np.nan_to_num(d[f"eval/{layer}/violation_rate"]).max() == 0
    assert np.nan_to_num(d["curve/violation_rate"]).max() == 0  # trained with a layer
    assert np.isfinite(d["curve/actor"]).all()
