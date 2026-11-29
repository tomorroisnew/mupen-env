"""Watch a checkpoint play the Shadow Link fight at normal game speed.

    python oot/play.py path/to/model.zip                    # one fight, then the game keeps running
    python oot/play.py path/to/model.zip --loop             # start a new fight every time one ends
    python oot/play.py path/to/model.zip --deterministic    # always take the most likely action
    python oot/play.py path/to/model.zip --facing 10        # print the facing angle every 10 steps
    python oot/play.py path/to/model.zip --pause-on facing  # freeze each time Link turns to face him

Hits, damage taken and turns toward/away from Shadow Link are printed as they happen.
When the fight ends (win, death or time limit) the result is printed and the emulator
keeps running with no buttons pressed, so the window stays open. Ctrl+C to quit.
"""
import argparse
import ctypes
import os
import sys

import numpy as np

START_DIR = os.getcwd()  # so a relative checkpoint path works from wherever this was run
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # emulator DLL and ROM paths are relative to the project root

from stable_baselines3 import PPO

from mupen64 import M64CMD_CORE_STATE_SET, M64CORE_SPEED_LIMITER
from oot.env import FACING_AWAY_DEGREES, LINK_HP_ADDR, N_STACK, ShadowLinkEnv

ROM_PATH = "oot/Legend of Zelda, The - Ocarina of Time (USA).z64"
SAVE_FILE = "oot/save_files/Shadow_Link_Fight2.st1"


def set_speed_limiter(env, enabled):
    """Normal game speed when enabled; init() turns it off for training."""
    value = ctypes.c_int(1 if enabled else 0)
    env.emu.core.CoreDoCommand(M64CMD_CORE_STATE_SET, M64CORE_SPEED_LIMITER, ctypes.byref(value))


def new_stack(first_obs):
    """Same observation as training (VecFrameStack, channels first): the newest frames,
    oldest first, zeros before the episode started."""
    stack = np.zeros((N_STACK, *first_obs.shape[1:]), np.uint8)
    stack[-1] = first_obs[0]
    return stack


def play_fight(env, model, deterministic, show_facing=0, pause_on=None):
    """Play one fight until it ends; return the final info, total reward, steps and
    the fraction of steps spent facing away. show_facing=N prints the angle every N steps.
    pause_on="facing" / "away" pauses the game each time Link turns that way."""
    stack = new_stack(env.reset()[0])  # reset() loads the savestate
    total_reward, steps = 0.0, 0
    hits_dealt, hits_taken = 0, 0
    away_steps, was_away = 0, None
    while True:
        action, _ = model.predict(stack, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        stack = np.concatenate([stack[1:], obs])
        total_reward += reward
        steps += 1

        # Facing: the same angle and threshold the reward uses
        angle = env._facing_angle()
        away = angle is not None and angle > FACING_AWAY_DEGREES
        facing_label = "--" if angle is None else f"{angle:5.1f} deg {'AWAY' if away else 'facing'}"
        if away:
            away_steps += 1
        if angle is not None and away != was_away:
            print(f"  step {steps:5d}: now {'FACING AWAY' if away else 'facing him'} ({angle:.1f} deg)")
            was_away = away
            # Freeze on the turn so the picture can be checked against the reading.
            # The emulator only advances inside step(), so not stepping keeps the game paused.
            if pause_on == ("away" if away else "facing"):
                input("    paused, press Enter to continue ")
        if show_facing and steps % show_facing == 0:
            print(f"  step {steps:5d}: {facing_label}  locked {int(env._locked_on())}")

        # The env counts hits; a change since last step means one just happened
        events = []
        if info["hits_dealt"] > hits_dealt:
            events.append("HIT Shadow Link")
        if info["hits_taken"] > hits_taken:
            events.append("took damage")
        hits_dealt, hits_taken = info["hits_dealt"], info["hits_taken"]
        if events:
            link_hp = env.emu.read_s16(LINK_HP_ADDR)
            shadow_hp = env._shadow_link_hp()
            print(f"  step {steps:5d}: {' + '.join(events):27} "
                  f"Link hp {link_hp:3d} ({link_hp / 16:.1f} hearts)  Shadow Link hp {shadow_hp}  "
                  f"[{facing_label}]")

        if terminated or truncated:
            return info, total_reward, steps, away_steps / steps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="checkpoint .zip to play")
    parser.add_argument("--loop", action="store_true",
                        help="start a new fight whenever one ends, instead of letting the game run on")
    parser.add_argument("--facing", type=int, default=0, metavar="N",
                        help="also print the facing angle every N steps (e.g. 10); turns are always printed")
    parser.add_argument("--pause-on", choices=["facing", "away"],
                        help="pause the game every time Link turns to face him (facing) or turns away "
                             "(away); press Enter in the terminal to continue")
    parser.add_argument("--deterministic", action="store_true",
                        help="always pick the most likely action (default: sample, like in training)")
    args = parser.parse_args()

    checkpoint = os.path.join(START_DIR, args.checkpoint)  # absolute paths pass through unchanged
    if not os.path.isfile(checkpoint):
        sys.exit(f"checkpoint not found: {checkpoint}")

    env = ShadowLinkEnv(ROM_PATH, SAVE_FILE)
    set_speed_limiter(env, True)
    model = PPO.load(checkpoint)
    print(f"playing {checkpoint}  (Ctrl+C to quit)")

    try:
        fight = 1
        while True:
            info, total_reward, steps, away = play_fight(env, model, args.deterministic, args.facing, args.pause_on)
            result = "WON" if info.get("won") else ("died" if env.emu.read_s16(LINK_HP_ADDR) <= 0 else "time limit")
            print(f"fight {fight}: {result} after {steps} steps, "
                  f"hits dealt {info.get('hits_dealt')}, hits taken {info.get('hits_taken')}, "
                  f"facing away {away:.0%} of the time, reward {total_reward:.1f}")
            fight += 1
            if not args.loop:
                break

        # Fight over: let go of every button and keep the game running so the window stays open
        env.emu.input_buttons(set())
        print("fight over, game keeps running. Ctrl+C to quit")
        while True:
            env.emu.get_frame()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
