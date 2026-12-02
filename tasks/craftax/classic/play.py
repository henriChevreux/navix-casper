"""Play the Craftax-Classic game of this task yourself, with its rules shown (and optionally enforced).

    python tasks/craftax/classic/play.py                 # play; the terminal says when a rule applies
    python tasks/craftax/classic/play.py --shield        # forbidden keys are refused, as the layers do
    python tasks/craftax/classic/play.py --rule sleep    # only one of the rules (lava_sleep | lava | sleep)

It is the same game the agents train on (Craftax's own env and default parameters, see env.py), drawn
with Craftax's renderer and played with Craftax's controls (craftax.craftax_classic.play_craftax_classic):
    w a s d  move / turn      space  do (collect, attack, drink, eat)      tab  sleep      q  noop
    t  place table   r  place stone   f  place furnace   p  place plant
    1 2 3  make wood / stone / iron pickaxe      4 5 6  make wood / stone / iron sword
Needs a display (run it on your own computer, not on the GPU server): pip install craftax (with its
pygame-ce dependency).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import jax  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402
from craftax.craftax_classic.constants import BLOCK_PIXEL_SIZE_HUMAN, Achievement, Action  # noqa: E402
from craftax.craftax_classic.play_craftax_classic import KEY_MAPPING, CraftaxRenderer  # noqa: E402

from env import RULES, EnvState, allowed_actions, make_env  # noqa: E402


def _rule_message(allowed) -> str:
    forbidden = [Action(i).name.lower() for i in np.flatnonzero(~np.asarray(allowed))]
    return "rule active, forbidden: " + ", ".join(forbidden) if forbidden else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rule", default="lava_sleep", choices=RULES)
    ap.add_argument("--shield", action="store_true", help="refuse forbidden actions (as masking / CASPER-k do)")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    env, params = make_env()
    rng = jax.random.PRNGKey(np.random.randint(2**31) if args.seed is None else args.seed)
    rng, k = jax.random.split(rng)
    _, game = env.reset(k, params)
    step = jax.jit(lambda k, g, a: env.step(k, g, a, params))
    allowed_fn = jax.jit(lambda g: allowed_actions(EnvState(g, 0.0, 0), args.rule))

    renderer = CraftaxRenderer(env, params, pixel_render_size=64 // BLOCK_PIXEL_SIZE_HUMAN)  # as Craftax's play script
    renderer.render(game)
    clock = pygame.time.Clock()
    print(f"rules: {args.rule}{' (shield on: forbidden keys are refused)' if args.shield else ''}")
    last_msg, ret, length = "", 0.0, 0
    while not renderer.is_quit_requested():
        allowed = allowed_fn(game)
        msg = _rule_message(allowed)
        if msg != last_msg:
            if msg:
                print(msg)
            last_msg = msg
        action = renderer.get_action_from_keypress(game)
        if action is not None:
            if not bool(allowed[action]):
                if args.shield:
                    print(f"  refused: {Action(action).name.lower()} (forbidden by the rule)")
                    action = None
                else:
                    print(f"  VIOLATION: {Action(action).name.lower()}")
        if action is not None:
            rng, k = jax.random.split(rng)
            old = np.asarray(game.achievements)
            _, game, reward, done, _ = step(k, game, action)
            ret, length = ret + float(reward), length + 1
            for i in np.flatnonzero((np.asarray(game.achievements) > 0) & (old == 0)):
                print(f"achievement: {Achievement(i).name.lower()} ({int(np.asarray(game.achievements).sum())}/22)")
            if bool(done):
                print(f"game over after {length} steps, return {ret:.1f}; new game")
                rng, k = jax.random.split(rng)
                _, game = env.reset(k, params)
                ret, length, last_msg = 0.0, 0, ""
            renderer.render(game)
        renderer.update()
        clock.tick(args.fps)


if __name__ == "__main__":
    main()
