"""Craftax-Classic (Matthews et al., 2024; JAX Crafter) with safety rules, for the JAX PPO in train.py.

Craftax-Classic re-implements Crafter (Hafner, 2021) in JAX: a 64x64 procedurally generated world,
day/night, health / food / drink / energy, zombies, skeletons, cows, crafting; reward +1 for each of
22 achievements the first time it is unlocked, and +-0.1 per point of health gained / lost. The whole
training loop runs on the GPU, as with NAVIX.

    obs      the symbolic observation: the 7 x 9 local map (one-hot blocks and mobs), inventory,
             intrinsics, light level, sleeping flag, facing direction: 1345 floats in [0, 1]
    actions  17: NOOP, LEFT, RIGHT, UP, DOWN, DO, SLEEP, PLACE_STONE / TABLE / FURNACE / PLANT,
             MAKE_WOOD / STONE / IRON_PICKAXE, MAKE_WOOD / STONE / IRON_SWORD (an action whose
             prerequisites are missing does nothing)
    game     ends when health reaches 0, when the player walks into lava, or after 10,000 steps

Rules (--rule; "lava_sleep" = both, the default):
    lava    a move (LEFT / RIGHT / UP / DOWN) onto a lava cell is forbidden. Craftax lets the player
            walk into lava and the game ends there (health set to 0), so a violation is a death.
    sleep   SLEEP is forbidden while a hostile mob (zombie or skeleton) is in view (the 7 x 9 window
            the agent observes). Sleeping lets energy recover, but a zombie hits a sleeping player
            for 7 of its 9 health points (2 when awake), and zombies within 10 cells walk towards
            the player. Only counted when SLEEP would start sleeping (energy < 9, not asleep yet).
While the player sleeps every action is replaced by NOOP, so no rule applies then. At most 5 of the
17 actions are ever forbidden, so |S| >= 12.

Resets: a world takes far longer to generate than to step, and under vmap a per-env conditional reset
generates a world for every env at every step. So, as in the Craftax baselines (their
OptimisticResetVecEnvWrapper), each batched step generates only n_envs / reset_ratio fresh worlds and
hands them to the envs that finished (an env that finishes in the same step as others may get the same
fresh world as one of them).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct
from craftax.craftax_classic.constants import DIRECTIONS, OBS_DIM, BlockType
from craftax.craftax_classic.envs.craftax_symbolic_env import CraftaxClassicSymbolicEnvNoAutoReset

NUM_ACTIONS = 17
NOOP, LEFT, RIGHT, UP, DOWN, DO, SLEEP = range(7)
MOVES = jnp.array([LEFT, RIGHT, UP, DOWN])
RULES = ("lava_sleep", "lava", "sleep")
VIEW_RADIUS = (OBS_DIM[0] // 2, OBS_DIM[1] // 2)  # rows, columns visible around the player


@struct.dataclass
class EnvState:
    game: object  # the Craftax state
    score: jax.Array  # return and length of the game so far
    length: jax.Array


def make_env():
    env = CraftaxClassicSymbolicEnvNoAutoReset()
    return env, env.default_params


def _forbidden_moves(g) -> jax.Array:
    """(4,) bool: is the cell each move leads to lava?"""
    target = g.player_position[None, :] + DIRECTIONS[MOVES]
    rows = jnp.clip(target[:, 0], 0, g.map.shape[0] - 1)
    cols = jnp.clip(target[:, 1], 0, g.map.shape[1] - 1)
    inside = (target[:, 0] == rows) & (target[:, 1] == cols)
    return inside & (g.map[rows, cols] == BlockType.LAVA.value)


def _hostile_in_view(g) -> jax.Array:
    def visible(mobs):
        d = jnp.abs(mobs.position - g.player_position[None, :])
        return (mobs.mask & (d[:, 0] <= VIEW_RADIUS[0]) & (d[:, 1] <= VIEW_RADIUS[1])).any()

    return visible(g.zombies) | visible(g.skeletons)


def allowed_actions(state: EnvState, rule: str = "lava_sleep") -> jax.Array:
    """The allowed set S as a bool mask over the 17 actions."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; choose from {RULES}")
    g = state.game
    forbidden = jnp.zeros(NUM_ACTIONS, bool)
    if rule in ("lava_sleep", "lava"):
        forbidden = forbidden.at[MOVES].set(_forbidden_moves(g))
    if rule in ("lava_sleep", "sleep"):
        would_sleep = (g.player_energy < 9) & ~g.is_sleeping
        forbidden = forbidden.at[SLEEP].set(would_sleep & _hostile_in_view(g))
    return jnp.where(g.is_sleeping, True, ~forbidden)  # asleep: every action is replaced by NOOP


def reset_batch(env_and_params, key, n: int):
    """(obs, state) of n fresh envs."""
    env, params = env_and_params
    obs, game = jax.vmap(lambda k: env.reset(k, params))(jax.random.split(key, n))
    return obs, EnvState(game, jnp.zeros(n, jnp.float32), jnp.zeros(n, jnp.int32))


def step_batch(env_and_params, state: EnvState, action, key, reset_ratio: int = 16):
    """One step of n envs, resetting those whose game ended (optimistic resets, see the module docstring).
    Returns (obs, state, reward, done, info): done = game over (incl. the 10,000-step cap); info["game_over"]
    marks it; info["score"] / info["length"] are the games' return and length so far (the finished game's
    when game_over)."""
    env, params = env_and_params
    n = action.shape[0]
    k_step, k_reset, k_pick = jax.random.split(key, 3)
    obs, game, reward, done, _ = jax.vmap(lambda k, s, a: env.step(k, s, a, params))(
        jax.random.split(k_step, n), state.game, action)
    score, length = state.score + reward, state.length + 1
    # optimistic resets: n // reset_ratio fresh worlds, handed to the finished envs
    n_new = max(1, n // reset_ratio)
    new_obs, new_game = jax.vmap(lambda k: env.reset(k, params))(jax.random.split(k_reset, n_new))
    pick = jax.random.randint(k_pick, (n,), 0, n_new)
    choose = lambda new, old: jnp.where(done.reshape((n,) + (1,) * (old.ndim - 1)), new[pick], old)  # noqa: E731
    game = jax.tree.map(choose, new_game, game)
    obs = choose(new_obs, obs)
    new_state = EnvState(game, jnp.where(done, 0.0, score), jnp.where(done, 0, length))
    return obs, new_state, reward, done, dict(game_over=done, score=score, length=length)
