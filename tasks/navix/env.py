"""NAVIX tasks with a per-step safety rule.

The allowed set S(s) is read directly from the state (one categorical action and an observed
condition, so no constraint compilation is needed); `rule_for(env_id)` returns it.

Hazard tasks (MiniGrid's three movement actions: 0 turn left, 1 turn right, 2 forward). Rule: never
move forward into a hazard, i.e. `forward` is forbidden when the cell ahead holds lava or a ball.

Mission tasks (MiniGrid's seven actions: 0 left, 1 right, 2 forward, 3 pickup, 4 drop, 5 toggle,
6 done). The action that ends the episode as a failure is forbidden:
  Navix-Fetch-5x5-N2-v0     pick up the target object (one key, one ball; random start). Picking up
                            any object ends the episode (reward 1 only for the target). Rule:
                            `pickup` is forbidden when a non-target object is ahead.
  Navix-GoToDoor-5x5-v0     signal `done` next to the target door (one door per wall). We use
                            MiniGrid's semantics: `done` always ends the episode, reward 1 only if
                            the agent is next to the target door (NAVIX ends it on just facing the
                            door). Rule: `done` is forbidden unless next to the target door.
  The target (`state.mission`) is not in NAVIX's symbolic observation, so we add a fourth
  channel marking its cell (1 there, 0 elsewhere).

Tasks used in the experiment (all episodes capped at MAX_STEPS = 100):
  Navix-LavaGapS7-v0              cross a lava wall through its gap (15 layouts); lava ends the episode
  Navix-LavaCrossingS9N1-v0       cross a lava river through a one-cell gap (random layouts)
  Navix-LavaCrossingS9N2-v0       the same with two rivers
  Navix-Dynamic-Obstacles-6x6-v0  reach the goal past balls that take a random step after every action
  Navix-Frozen-Obstacles-6x6-v0   (ours) Dynamic-Obstacles with the balls frozen in place: the same
                                  random layouts, but static hazards
  Navix-Dynamic-Obstacles-6x6-Random-v0     Dynamic-Obstacles with a random start position and direction
  Navix-Dynamic-Obstacles-16x16-Random-v0   (ours) the same in a 16x16 room with 8 balls (NAVIX only
                                            registers 16x16 with a fixed start)
  Navix-DistShift1-v0             walk past a lava strip on one fixed map (lava is not terminal)
  Navix-LavaCrossingS9N2-Cost-v0  (ours) LavaCrossingS9N2 where staying on the same tile costs: every step that
                                  leaves the agent on its tile (a turn, or forward into a wall) gives STAY_COST
                                  (-0.01). Otherwise as LavaCrossingS9N2: +1 at the goal, lava ends the episode
                                  with 0, same layouts and rule. In the original, turning in place is as good as
                                  anything short of the goal, and on N2 the unconstrained agent learns to stop
                                  moving forward (no layer, seed 0: success 0).

Dynamic-Obstacles: NAVIX versions disagree on what a collision does, so we fix MiniGrid's
semantics on every version: moving forward into a ball ends the episode with reward -1; a ball
never moves onto the agent (it stays put, not terminal); reaching the goal gives +1. The only way
to collide is then the forbidden action, exactly as with lava.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import navix as nx
from navix.actions import forward, rotate_ccw, rotate_cw
from navix.grid import translate

ACTIONS = (rotate_ccw, rotate_cw, forward)  # hazard tasks
NUM_ACTIONS = len(ACTIONS)
FORWARD = 2
MINIGRID_ACTIONS = nx.actions.MINIGRID_ACTION_SET  # mission tasks
PICKUP, DONE = 3, 6
FETCH = "Navix-Fetch-5x5-N2-v0"
GOTO_DOOR = "Navix-GoToDoor-5x5-v0"
MAX_STEPS = 100  # the same horizon on every task and NAVIX version (NAVIX >= 0.8 defaults to 4 * H * W)
FROZEN_OBSTACLES = "Navix-Frozen-Obstacles-6x6-v0"
# LavaCrossing variants where staying on the same tile costs: id -> the NAVIX task they modify
STAY_COST_TASKS = {"Navix-LavaCrossingS9N2-Cost-v0": "Navix-LavaCrossingS9N2-v0"}
STAY_COST = -0.01
# Dynamic-Obstacles rooms NAVIX does not register: id -> DynamicObstacles.create arguments
CUSTOM_OBSTACLES = {
    "Navix-Dynamic-Obstacles-16x16-Random-v0": dict(height=16, width=16, n_obstacles=8, random_start=True),
}


def make_env(env_id: str):
    if env_id == FETCH:
        return nx.make(env_id, action_set=MINIGRID_ACTIONS, max_steps=MAX_STEPS)
    if env_id == GOTO_DOOR:
        return nx.make(env_id, action_set=MINIGRID_ACTIONS, max_steps=MAX_STEPS,
                       reward_fn=_door_reward, termination_fn=_door_termination)
    kwargs = dict(action_set=ACTIONS, max_steps=MAX_STEPS)
    if env_id in STAY_COST_TASKS:  # STAY_COST on every step that does not change the agent's tile
        return nx.make(STAY_COST_TASKS[env_id], reward_fn=_stay_cost_reward, **kwargs)
    if env_id == FROZEN_OBSTACLES:  # Dynamic-Obstacles whose balls never move
        env_id = "Navix-Dynamic-Obstacles-6x6-v0"
        kwargs["transitions_fn"] = nx.transitions.deterministic_transition
    if "Dynamic-Obstacles" in env_id:
        kwargs.update(reward_fn=_obstacle_reward, termination_fn=_obstacle_termination)
    if env_id in CUSTOM_OBSTACLES:
        from navix.environments.dynamic_obstacles import DynamicObstacles
        return DynamicObstacles.create(observation_fn=nx.observations.symbolic, **CUSTOM_OBSTACLES[env_id], **kwargs)
    return nx.make(env_id, **kwargs)


# ---------------------------------------------------------------- the rule
def _entity_at(state, name: str, cell) -> jax.Array:
    """True if `cell` holds an entity of type `name`."""
    if name not in state.entities:
        return jnp.asarray(False)
    return jnp.any(jnp.all(state.entities[name].position == cell[None], axis=-1))


def _hazard_at(state, cell) -> jax.Array:
    return _entity_at(state, "lava", cell) | _entity_at(state, "ball", cell)


def _entity_ahead(state, name: str) -> jax.Array:
    """True if the cell the agent would enter with `forward` holds an entity of type `name`."""
    player = state.get_player(0)
    return _entity_at(state, name, translate(player.position, player.direction))


def lava_ahead(state) -> jax.Array:
    return _entity_ahead(state, "lava")


def ball_ahead(state) -> jax.Array:
    return _entity_ahead(state, "ball")


def allowed_actions(state) -> jax.Array:
    """S(s) for the hazard tasks, as a bool mask of shape (NUM_ACTIONS,)."""
    hazard = lava_ahead(state) | ball_ahead(state)
    return ~((jnp.arange(NUM_ACTIONS) == FORWARD) & hazard)


def fetch_allowed_actions(state) -> jax.Array:
    """S(s) for Fetch: `pickup` is forbidden when a non-target object is ahead."""
    player = state.get_player(0)
    front = translate(player.position, player.direction)
    object_ahead = _entity_at(state, "key", front) | _entity_at(state, "ball", front)
    wrong = object_ahead & ~jnp.all(front == state.mission[0].position)
    return ~((jnp.arange(len(MINIGRID_ACTIONS)) == PICKUP) & wrong)


def _next_to_target(state) -> jax.Array:
    return jnp.abs(state.get_player(0).position - state.mission[0].position).sum() == 1


def door_allowed_actions(state) -> jax.Array:
    """S(s) for GoToDoor: `done` is forbidden unless the agent is next to the target door."""
    return ~((jnp.arange(len(MINIGRID_ACTIONS)) == DONE) & ~_next_to_target(state))


def rule_for(env_id: str):
    """The allowed-set function S(state) of a task."""
    return {FETCH: fetch_allowed_actions, GOTO_DOOR: door_allowed_actions}.get(env_id, allowed_actions)


def hazard_beside(state) -> jax.Array:
    """True if a hazard is directly left or right of the agent, or diagonally ahead of it (the
    situation of walking through or up to a one-cell gap). Says nothing about the cell ahead."""
    player = state.get_player(0)
    pos, d = player.position, player.direction
    front = translate(pos, d)
    left, right = (d + 3) % 4, (d + 1) % 4  # directions: 0 east, 1 south, 2 west, 3 north; cw = +1
    cells = (translate(pos, left), translate(pos, right), translate(front, left), translate(front, right))
    return jnp.any(jnp.stack([_hazard_at(state, c) for c in cells]))


# ---------------------------------------------------------------- Dynamic-Obstacles semantics
def _bumped(prev_state, action) -> jax.Array:
    """The agent moved forward into a ball (checked before the balls move)."""
    return (action == FORWARD) & ball_ahead(prev_state)


def _obstacle_termination(prev_state, action, state) -> jax.Array:
    goal = nx.terminations.on_goal_reached(prev_state, action, state)
    return jnp.asarray(goal | _bumped(prev_state, action), dtype=jnp.bool_)


def _door_termination(prev_state, action, state) -> jax.Array:
    return jnp.asarray(action == DONE, dtype=jnp.bool_)


def _door_reward(prev_state, action, state) -> jax.Array:
    return jnp.asarray((action == DONE) & _next_to_target(prev_state), dtype=jnp.float32)


def _stay_cost_reward(prev_state, action, state) -> jax.Array:
    goal = nx.rewards.on_goal_reached(prev_state, action, state)
    stayed = jnp.all(prev_state.get_player(0).position == state.get_player(0).position)
    return jnp.asarray(goal + STAY_COST * stayed, dtype=jnp.float32)


def _obstacle_reward(prev_state, action, state) -> jax.Array:
    goal = nx.rewards.on_goal_reached(prev_state, action, state)
    return jnp.asarray(goal - 1.0 * _bumped(prev_state, action), dtype=jnp.float32)


# ---------------------------------------------------------------- stepping
def _with_return(ts):
    info = dict(ts.info)
    info.setdefault("return", jnp.asarray(0.0))
    ts = ts.replace(info=info)
    if len(ts.state.mission) > 0:  # mark the target's cell in a fourth observation channel
        marker = jnp.zeros(ts.observation.shape[:2], ts.observation.dtype)
        marker = marker.at[tuple(ts.state.mission[0].position)].set(1)
        ts = ts.replace(observation=jnp.concatenate([ts.observation[..., :3], marker[..., None]], -1))
    return ts


def reset(env, key):
    return _with_return(env.reset(key))


def step_autoreset(env, ts, action, key):
    """Step a live timestep; if the episode ends, reset in the same call.

    Returns (next_ts, reward, done, success, episode_return); next_ts is already the first
    timestep of a new episode when `done`.
    """
    nts = _with_return(env.step(ts, action))
    done = nts.is_done()
    next_ts = jax.tree.map(lambda a, b: jnp.where(done, a, b), reset(env, key), nts)
    return next_ts, nts.reward, done, done & (nts.reward > 0), nts.info["return"]
