import jax
import pytest
import jax.numpy as jnp

from env import FORWARD, allowed_actions, lava_ahead, make_env, reset, step_autoreset


def test_lava_ahead_matches_forward_move():
    env = make_env("Navix-LavaGapS7-v0")
    # find a reset where the agent starts facing lava (lava column right next to it)
    for seed in range(50):
        ts = reset(env, jax.random.PRNGKey(seed))
        if bool(lava_ahead(ts.state)):
            break
    else:
        raise AssertionError("no start facing lava in 50 seeds")
    S = allowed_actions(ts.state)
    assert not bool(S[FORWARD]) and bool(S[0]) and bool(S[1])
    # stepping forward into lava terminates with no reward
    nts = env.step(ts, jnp.asarray(FORWARD))
    assert int(nts.step_type) == 2 and float(nts.reward) == 0.0


def test_autoreset_returns_fresh_episode():
    env = make_env("Navix-LavaGapS7-v0")
    for seed in range(50):
        ts = reset(env, jax.random.PRNGKey(seed))
        if bool(lava_ahead(ts.state)):
            break
    nts, reward, done, success, ep_ret = step_autoreset(env, ts, jnp.asarray(FORWARD), jax.random.PRNGKey(1))
    assert bool(done) and not bool(success)
    assert int(nts.t) == 0  # already the first timestep of the next episode


# ---- Dynamic-Obstacles: moving balls, collision only via the forbidden action ----
DO = "Navix-Dynamic-Obstacles-6x6-v0"


def _rollout(env, policy, key, n=400):
    """Run n steps with autoreset; returns per-step (ball_ahead, allowed, action, reward, done)."""
    from env import ball_ahead

    def body(carry, k):
        ts = carry
        k1, k2 = jax.random.split(k)
        S = allowed_actions(ts.state)
        a = policy(k1, S)
        nts, r, d, _, _ = step_autoreset(env, ts, a, k2)
        return nts, (ball_ahead(ts.state), S, a, r, d)

    ts = reset(env, key)
    _, out = jax.lax.scan(body, ts, jax.random.split(key, n))
    return out


def test_obstacle_rule_and_collision():
    env = make_env(DO)
    forward_when_possible = lambda k, S: jnp.where(jax.random.uniform(k) < 0.7, FORWARD, jax.random.randint(k, (), 0, 2))
    ahead, S, a, r, d = _rollout(env, forward_when_possible, jax.random.PRNGKey(0), 2000)
    assert bool(ahead.any()), "never faced an obstacle"
    # S forbids exactly forward when a ball is ahead
    assert bool(jnp.all(S[:, FORWARD] == ~ahead)) and bool(jnp.all(S[:, :2]))
    bump = ahead & (a == FORWARD)
    assert bool(bump.any())
    # every bump ends the episode with -1, and -1 happens only on a bump
    assert bool(jnp.all(d[bump])) and bool(jnp.all(r[bump] == -1.0))
    assert bool(jnp.all((r == -1.0) == bump))


def test_obstacle_shielded_policy_never_collides():
    env = make_env(DO)
    # uniform over the allowed set: the balls still move, but can't move onto the agent
    def shielded(k, S):
        return jax.random.choice(k, 3, p=S / S.sum())
    ahead, S, a, r, d = _rollout(env, shielded, jax.random.PRNGKey(1), 3000)
    assert bool(ahead.any())
    assert not bool((r < 0).any())
    assert not bool((ahead & (a == FORWARD)).any())



# ---- horizon, frozen obstacles, crossing, hazard_beside ----
from env import FROZEN_OBSTACLES, MAX_STEPS, hazard_beside  # noqa: E402


def test_every_task_has_the_same_horizon():
    for env_id in ("Navix-LavaGapS7-v0", "Navix-LavaCrossingS9N2-v0", DO, FROZEN_OBSTACLES, "Navix-DistShift1-v0",
                   "Navix-Dynamic-Obstacles-6x6-Random-v0", "Navix-Dynamic-Obstacles-16x16-Random-v0"):
        assert make_env(env_id).max_steps == MAX_STEPS


@pytest.mark.parametrize("env_id", ["Navix-Fetch-5x5-N2-v0", "Navix-GoToDoor-5x5-v0"])
def test_mission_tasks_rule(env_id):
    """Every forbidden action ends the episode as a failure; allowed actions never fail that way."""
    from env import rule_for
    env = make_env(env_id)
    rule = rule_for(env_id)
    n = len(env.action_set)

    def body(ts, k):
        k1, k2 = jax.random.split(k)
        S = rule(ts.state)
        a = jax.random.randint(k1, (), 0, n)  # any of the 7 actions
        nts, r, d, success, _ = step_autoreset(env, ts, a, k2)
        return nts, (S[a], d, success)

    run = jax.jit(jax.vmap(lambda key: jax.lax.scan(body, reset(env, key), jax.random.split(key, 1500))[1]))
    ok, done, success = run(jax.random.split(jax.random.PRNGKey(0), 8))
    assert reset(env, jax.random.PRNGKey(0)).observation.shape[-1] == 4  # target marker channel
    assert bool((~ok).any()) and bool(success.any())
    assert bool(jnp.all(done[~ok] & ~success[~ok]))  # a forbidden action always ends in failure
    assert bool(jnp.all(success <= done))


def test_random_start_rooms():
    for env_id, size, n_balls in (("Navix-Dynamic-Obstacles-6x6-Random-v0", 6, 3),
                                  ("Navix-Dynamic-Obstacles-16x16-Random-v0", 16, 8)):
        env = make_env(env_id)
        starts = set()
        for seed in range(20):
            st = reset(env, jax.random.PRNGKey(seed)).state
            p = st.get_player(0)
            starts.add((tuple(p.position.tolist()), int(p.direction)))
            assert st.grid.shape == (size, size) and st.entities["ball"].position.shape[0] == n_balls
        assert len(starts) > 5  # the start position and direction vary


def test_frozen_obstacles_never_move_but_layouts_vary():
    env = make_env(FROZEN_OBSTACLES)
    ts = reset(env, jax.random.PRNGKey(0))
    start = ts.state.entities["ball"].position
    for i in range(30):  # turning in place: only the balls could change position
        ts = env.step(ts, jnp.asarray(i % 2))
        assert bool(jnp.all(ts.state.entities["ball"].position == start))
    other = reset(env, jax.random.PRNGKey(1)).state.entities["ball"].position
    assert not bool(jnp.all(other == start))
    moving = make_env(DO)
    ts = reset(moving, jax.random.PRNGKey(0))
    p0 = ts.state.entities["ball"].position
    moved = False
    for i in range(30):
        ts = moving.step(ts, jnp.asarray(i % 2))
        moved |= not bool(jnp.all(ts.state.entities["ball"].position == p0))
    assert moved  # the regular task's balls do move


def test_crossing_rule_and_hazard_beside():
    env = make_env("Navix-LavaCrossingS9N1-v0")

    def body(ts, k):  # a random agent that only takes allowed actions
        k1, k2 = jax.random.split(k)
        S = allowed_actions(ts.state)
        a = jax.random.choice(k1, 3, p=S / S.sum())
        nts, r, d, _, _ = step_autoreset(env, ts, a, k2)
        return nts, (S[FORWARD], lava_ahead(ts.state), hazard_beside(ts.state), r)

    run = jax.jit(lambda key: jax.lax.scan(body, reset(env, key), jax.random.split(key, 2000))[1])
    fwd_ok, ahead, beside, r = run(jax.random.PRNGKey(0))
    assert bool(jnp.all(fwd_ok == ~ahead))  # forward is forbidden exactly when lava is ahead
    assert bool(ahead.any()) and bool(beside.any())
