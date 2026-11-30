"""Seaquest in JAXtari (a JAX re-implementation of the Atari game) with the rule "surface when
oxygen is low", for the JAX PPO in train.py.

JAXtari (github.com/k4ntz/JAXAtari) re-implements Seaquest in JAX, so the whole training loop
(env, policy, PPO) runs on the GPU, as with NAVIX. It is not the ALE emulator: dynamics and scores
are close to, but not exactly, the original game's.

Env stack (JAXtari's standard order):
    jaxtari.make("seaquest")            the game, the minimal ALE action set (all 18 actions)
    AtariWrapper                        sticky actions 0.25, up to 30 no-ops and FIRE on reset,
                                        episodic life (optional), truncation at max_episode_steps
    ObjectCentricWrapper                4 frames per agent step, a stack of the last 4 object-centric
                                        frames, rewards clipped to their sign (autoreset on game over)
    Flatten + NormalizeObservation      one float32 vector in [0, 1]: 4 x 284 features (positions,
                                        sizes and activity of the player, divers, enemies and
                                        missiles; oxygen, score, lives, divers collected)
    LogWrapper                          the raw (unclipped) score and length of each game

Rule (ccn-rl's seaquest_low_oxygen_go_up.cnf, with the flag fixed as in our ALE Seaquest study):
    low oxygen  :=  0 < oxygen < OXYGEN_THRESHOLD, under water, not in a death animation
    low oxygen  ->  the action moves up: one of UP, UPRIGHT, UPLEFT, UPFIRE, UPRIGHTFIRE, UPLEFTFIRE
It is read from the game state (oxygen 0..64, as in the ALE; player_y = 46 at the surface; a
non-zero death_counter during the death and surfacing animations). Without the extra conditions the
rule would also fire while the oxygen refills at the surface after a respawn and while the
submarine explodes, where moving up means nothing.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxtari
from jaxtari.wrappers import (AtariWrapper, FlattenObservationWrapper, LogWrapper, NormalizeObservationWrapper,
                              ObjectCentricWrapper)

NUM_ACTIONS = 18
UP_ACTIONS = (2, 6, 7, 10, 14, 15)  # UP, UPRIGHT, UPLEFT, UPFIRE, UPRIGHTFIRE, UPLEFTFIRE
OXYGEN_THRESHOLD = 20  # ccn-rl's low-oxygen threshold
SURFACE_Y = 46  # player_y at the surface

UP_MASK = jnp.zeros(NUM_ACTIONS, bool).at[jnp.array(UP_ACTIONS)].set(True)


def make_env(episodic_life: bool = True, sticky: float = 0.25, max_episode_steps: int = 27_000,
             clip_reward: bool = True):
    """The wrapped env (see the module docstring). max_episode_steps is in agent steps (4 frames each)."""
    env = AtariWrapper(jaxtari.make("seaquest"), sticky_actions=sticky, episodic_life=episodic_life,
                       max_frames_per_episode=4 * max_episode_steps)
    env = ObjectCentricWrapper(env, frame_stack_size=4, frame_skip=4, clip_reward=clip_reward)
    env = NormalizeObservationWrapper(FlattenObservationWrapper(env), dtype=jnp.float32)
    return LogWrapper(env)


def game_state(state):
    """The Seaquest state inside the wrappers' state (LogWrapper > ObjectCentricWrapper > AtariWrapper)."""
    return state.atari_state.atari_state.env_state


def low_oxygen(state, threshold: int = OXYGEN_THRESHOLD) -> jax.Array:
    """The rule's condition, for one env."""
    g = game_state(state)
    return (g.oxygen > 0) & (g.oxygen < threshold) & (g.player_y > SURFACE_Y) & (g.death_counter == 0)


def allowed_actions(state, threshold: int = OXYGEN_THRESHOLD) -> jax.Array:
    """The allowed set S as a bool mask over the 18 actions: the up actions at low oxygen, else all."""
    return jnp.where(low_oxygen(state, threshold), UP_MASK, True)


def reset(env, key):
    """(obs, state) of one env."""
    return env.reset(key)


def step(env, state, action):
    """One agent step (4 frames) of one env, resetting it when the game ends.
    Returns (obs, state, reward, done, info): reward clipped to its sign; done = terminated (a lost
    life with episodic_life, else game over) or truncated; info["game_over"] marks the end of a game
    (game over or truncation, not a lost life) and info["score"] / info["length"] its raw score and
    length in agent steps."""
    obs, state, reward, terminated, truncated, info = env.step(state, action)
    return obs, state, reward, terminated | truncated, dict(game_over=info["returned_episode"],
                                                           score=info["returned_episode_returns"],
                                                           length=info["returned_episode_lengths"])
