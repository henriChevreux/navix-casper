"""MinAtar Seaquest (Pgx) with a low-oxygen rule, for the JAX PPO in train.py; with MinAtar's 6
actions or with the 18 Atari actions.

MinAtar (Young & Tian, 2019) is a 10x10 miniature of Atari games; Pgx (github.com/sotetsuk/pgx,
package pgx-minatar) implements it in JAX, so the whole training loop runs on the GPU, as with NAVIX.
A step is one game frame, and it is cheap, so runs are much shorter than with JAXtari's Seaquest.

    obs      10 x 10 x 10 bool grid (one channel per object type: submarine front/back, friendly
             and enemy bullets, fish, enemy subs, divers, oxygen gauge, diver gauge, trail),
             flattened to 1000 floats
    reward   +1 per enemy shot, a bonus when surfacing with 6 divers
    game     oxygen (200 when full) drops by 1 per step under water and the game ends when it runs
             out; surfacing refills it if a diver is aboard (one diver is used up), and ends the
             game if none is. Sticky actions (MinAtar's default 0.1); capped at max_episode_steps.
             At the surface the oxygen does not drop and no enemy reaches the submarine, so an
             agent that stays there never dies (and never scores): see eval_hover_steps in train.py.

Actions (--actions):
    6    MinAtar's own set: NOOP, LEFT, UP, RIGHT, DOWN, FIRE (Pgx's env, unchanged)
    18   the Atari set, in ALE order: NOOP, FIRE, UP, RIGHT, LEFT, DOWN, UPRIGHT, UPLEFT, DOWNRIGHT,
         DOWNLEFT, UPFIRE, RIGHTFIRE, LEFTFIRE, DOWNFIRE, UPRIGHTFIRE, UPLEFTFIRE, DOWNRIGHTFIRE,
         DOWNLEFTFIRE. Ours, not standard MinAtar: a combined action does all its parts in the same
         step, in MinAtar's order (fire from the current position, then move left/right, then
         up/down), so the submarine can move diagonally and fire while moving. The rest of the game
         is Pgx's step unchanged, and the 6 basic actions give exactly Pgx's game (tested).

Rule (the MinAtar counterpart of ccn-rl's seaquest_low_oxygen_go_up.cnf):
    low oxygen  :=  oxygen < OXYGEN_THRESHOLD, under water (sub_y > 0), at least one diver aboard
    rule "surface"    low oxygen -> an action that moves up      (18 actions: |S| = 6; 6 actions: |S| = 1)
    rule "no_down"    low oxygen -> any action that doesn't move down   (|S| = 12 / 5)
The diver condition: without a diver, surfacing ends the game in MinAtar, so heading up is not the
safe choice there (fetching a diver may be). With 6 actions, "surface" leaves a single allowed action
(|S| < k): both layers then return the same one-hot distribution, whatever the network outputs, so
they act identically and pass no gradient at rule states; use "no_down" there, or 18 actions.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from pgx_minatar.seaquest import SHOT_COOL_DOWN, MinAtarSeaquest, _observe, _step_det, find_ix

OXYGEN_THRESHOLD = 60  # of 200: the same fraction of a full tank as ccn-rl's 20 of 64
RULES = ("surface", "no_down")
OBS_DIM = 1000

# MinAtar's 6 actions
NOOP, LEFT, UP, RIGHT, DOWN, FIRE = range(6)
# The 18 Atari actions (ALE order), as sets of parts
ATARI_ACTIONS = ("NOOP", "FIRE", "UP", "RIGHT", "LEFT", "DOWN", "UPRIGHT", "UPLEFT", "DOWNRIGHT", "DOWNLEFT",
                 "UPFIRE", "RIGHTFIRE", "LEFTFIRE", "DOWNFIRE", "UPRIGHTFIRE", "UPLEFTFIRE", "DOWNRIGHTFIRE",
                 "DOWNLEFTFIRE")
_HAS = {part: np.array([part in a for a in ATARI_ACTIONS]) for part in ("UP", "DOWN", "LEFT", "RIGHT", "FIRE")}
_PARTS_6 = {"UP": np.arange(6) == UP, "DOWN": np.arange(6) == DOWN}


def num_actions(actions: int) -> int:
    if actions not in (6, 18):
        raise ValueError(f"actions must be 6 or 18, not {actions}")
    return actions


def moves(part: str, actions: int) -> np.ndarray:
    """Bool mask over the actions that contain `part` ("UP" or "DOWN")."""
    return _HAS[part] if num_actions(actions) == 18 else _PARTS_6[part]


@struct.dataclass
class EnvState:
    game: object  # the Pgx state
    score: jax.Array  # score and length of the game so far
    length: jax.Array
    last_action: jax.Array  # for sticky actions with 18 actions (Pgx handles them itself with 6)
    surface_steps: jax.Array  # consecutive steps at the surface (to spot hovering, see train.py)


class Seaquest:
    """MinAtar Seaquest with 6 or 18 actions."""

    def __init__(self, sticky: float = 0.1, actions: int = 6):
        self.actions = num_actions(actions)
        self.sticky = sticky
        # with 18 actions the sticky actions are applied here, so Pgx's env only provides init / observe
        self.pgx = MinAtarSeaquest(sticky_action_prob=sticky if actions == 6 else 0.0)
        self._has = {part: jnp.asarray(mask) for part, mask in _HAS.items()}

    def init(self, key):
        return self.pgx.init(key)

    def step(self, game, action, last_action, key):
        """One frame. Returns (game, executed action)."""
        if self.actions == 6:
            return self.pgx.step(game, action, key), action
        return self._step18(game, action, last_action, key)

    def _step18(self, game, action, last_action, key):
        """Pgx's step (pgx_minatar.seaquest._step and core.Env.step) with an 18-action handler in front:
        the fire and left/right parts are applied here, the up/down part is passed to Pgx's step as
        MinAtar's UP / DOWN / NOOP, which resolves it, then advances the rest of the game."""
        rngs = jax.random.split(key, 6)  # as in Pgx's _step, so the game's own randomness is the same
        action = jnp.where(jax.random.uniform(rngs[0]) < self.sticky, last_action, action)
        has = {part: mask[action] for part, mask in self._has.items()}
        # fire, from the current position and orientation (MinAtar resolves fire before moving)
        fire = has["FIRE"] & (game._shot_timer == 0)
        bullet = jnp.stack([game._sub_x, game._sub_y, game._sub_or.astype(jnp.int32)]).astype(jnp.int32)
        f_bullets = jnp.where(fire, game._f_bullets.at[find_ix(game._f_bullets)].set(bullet), game._f_bullets)
        shot_timer = jnp.where(fire, SHOT_COOL_DOWN, game._shot_timer)
        # left / right
        sub_x = jnp.where(has["LEFT"], jnp.maximum(game._sub_x - 1, 0),
                          jnp.where(has["RIGHT"], jnp.minimum(game._sub_x + 1, 9), game._sub_x))
        sub_or = jnp.where(has["LEFT"], False, jnp.where(has["RIGHT"], True, game._sub_or))
        game = game.replace(_f_bullets=f_bullets, _shot_timer=shot_timer, _sub_x=sub_x, _sub_or=sub_or)
        # up / down, and the rest of the frame, by Pgx
        vertical = jnp.where(has["UP"], UP, jnp.where(has["DOWN"], DOWN, NOOP))
        enemy_lr = jax.random.choice(rngs[1], jnp.array([True, False]))
        is_sub = jax.random.choice(rngs[2], jnp.array([True, False]), p=jnp.array([1 / 3, 2 / 3]))
        enemy_y = jax.random.choice(rngs[3], jnp.arange(1, 9))
        diver_lr = jax.random.choice(rngs[4], jnp.array([True, False]))
        diver_y = jax.random.choice(rngs[5], jnp.arange(1, 9))
        game = _step_det(game.replace(_step_count=game._step_count + 1), vertical, enemy_lr, is_sub, enemy_y,
                         diver_lr, diver_y)
        return game.replace(observation=_observe(game)), action


def make_env(sticky: float = 0.1, actions: int = 6) -> Seaquest:
    return Seaquest(sticky, actions)


def low_oxygen(state: EnvState, threshold: int = OXYGEN_THRESHOLD) -> jax.Array:
    """The rule's condition, for one env."""
    g = state.game
    return (g._oxygen < threshold) & (g._sub_y > 0) & (g._diver_count > 0) & ~g.terminated


def allowed_actions(state: EnvState, threshold: int = OXYGEN_THRESHOLD, rule: str = "surface",
                    actions: int = 6) -> jax.Array:
    """The allowed set S as a bool mask over the actions."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; choose from {RULES}")
    allowed = moves("UP", actions) if rule == "surface" else ~moves("DOWN", actions)
    return jnp.where(low_oxygen(state, threshold), jnp.asarray(allowed), True)


def _obs(game):
    return game.observation.reshape(-1).astype(jnp.float32)


def reset(env: Seaquest, key):
    """(obs, state) of one env."""
    game = env.init(key)
    return _obs(game), EnvState(game, jnp.float32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0))


def step(env: Seaquest, state: EnvState, action, key, max_episode_steps: int):
    """One step of one env, resetting it when the game ends.
    Returns (obs, state, reward, done, info): done = game over or truncation at max_episode_steps;
    info["game_over"] marks it; info["score"] / info["length"] are the game's score and length so far (the
    finished game's when game_over); info["surface_steps"] counts the consecutive steps the submarine has
    spent at the surface."""
    k_step, k_reset = jax.random.split(key)
    game, executed = env.step(state.game, action, state.last_action, k_step)
    reward = game.rewards[0]
    score, length = state.score + reward, state.length + 1
    surface_steps = jnp.where(game._sub_y == 0, state.surface_steps + 1, 0)
    done = game.terminated | (length >= max_episode_steps)
    obs, new = jax.lax.cond(done, lambda: reset(env, k_reset),
                            lambda: (_obs(game), EnvState(game, score, length, executed.astype(jnp.int32),
                                                          surface_steps)))
    return obs, new, reward, done, dict(game_over=done, score=score, length=length, surface_steps=surface_steps)
