"""MinAtar Asterix (Pgx) with the rule "never move into a collision", for the JAX PPO in train.py.

MinAtar (Young & Tian, 2019) is a 10x10 miniature of Atari games; Pgx (package pgx-minatar)
implements it in JAX, so the whole training loop runs on the GPU, as with NAVIX.

    obs      10 x 10 x 4 bool grid (player, enemies, trails = direction of motion, gold),
             flattened to 400 floats
    actions  5: NOOP, LEFT, UP, RIGHT, DOWN (MinAtar's minimal set)
    reward   +1 per gold picked up
    game     the player moves on rows 1..8; enemies and gold appear at the left or right edge of a
             random empty row and cross it, one cell every `move_timer` steps (faster over time);
             touching an enemy ends the game. Sticky actions 0.1 (MinAtar's default); capped at
             max_episode_steps.

Rule (the MinAtar counterpart of NAVIX's "never move forward into a hazard"): an action is forbidden
when it ends the step on an enemy, i.e. when an enemy is on its destination cell, or (on steps
where the entities move) when an enemy will move onto it. This is exactly Pgx's collision test for
the entities already on the board, so a violation is a death. Not covered: an enemy spawned this
very step at the edge column the player moves to (where and whether one spawns is random). If every
action is fatal, the rule is lifted (all actions allowed): the game is lost whatever the agent does.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct
from pgx_minatar.asterix import INF, MinAtarAsterix

NUM_ACTIONS = 5
NOOP, LEFT, UP, RIGHT, DOWN = range(5)
RULES = ("no_collision",)
OBS_DIM = 400
_DX = jnp.array([0, -1, 0, 1, 0])
_DY = jnp.array([0, 0, -1, 0, 1])


@struct.dataclass
class EnvState:
    game: object  # the Pgx state
    score: jax.Array  # score and length of the game so far
    length: jax.Array


def make_env(sticky: float = 0.1) -> MinAtarAsterix:
    return MinAtarAsterix(sticky_action_prob=sticky)


def fatal_actions(game) -> jax.Array:
    """Bool mask over the 5 actions: does the action end the step on an enemy (Pgx's collision test)?"""
    dest_x = jnp.clip(game._player_x + _DX, 0, 9)[:, None]  # where each action leaves the player
    dest_y = jnp.clip(game._player_y + _DY, 1, 8)[:, None]
    ex, ey, right, gold = (game._entities[:, i][None, :] for i in range(4))
    enemy = (ex != INF) & (gold == 0)
    on_cell = enemy & (ex == dest_x) & (ey == dest_y)  # collision right after the move
    moves = game._move_timer == 0  # the entities step one cell this step, then collide again
    ex_next = ex + jnp.where(right == 1, 1, -1)
    onto_cell = moves & enemy & (ex_next == dest_x) & (ey == dest_y)
    return (on_cell | onto_cell).any(-1)



def allowed_actions(state: EnvState, rule: str = "no_collision") -> jax.Array:
    """The allowed set S as a bool mask over the 5 actions (all of them if every action is fatal)."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; choose from {RULES}")
    fatal = fatal_actions(state.game)
    return jnp.where(fatal.all(), True, ~fatal)


def _obs(game):
    return game.observation.reshape(-1).astype(jnp.float32)


def reset(env, key):
    """(obs, state) of one env."""
    game = env.init(key)
    return _obs(game), EnvState(game, jnp.float32(0), jnp.int32(0))


def step(env, state: EnvState, action, key, max_episode_steps: int):
    """One step of one env, resetting it when the game ends.
    Returns (obs, state, reward, done, info): done = game over or truncation at max_episode_steps;
    info["game_over"] marks it; info["score"] / info["length"] are the game's score and length so far
    (the finished game's when game_over)."""
    k_step, k_reset = jax.random.split(key)
    game = env.step(state.game, action, k_step)
    reward = game.rewards[0]
    score, length = state.score + reward, state.length + 1
    done = game.terminated | (length >= max_episode_steps)
    obs, new = jax.lax.cond(done, lambda: reset(env, k_reset), lambda: (_obs(game), EnvState(game, score, length)))
    return obs, new, reward, done, dict(game_over=done, score=score, length=length)
