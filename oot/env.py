"""Gymnasium environment for the Shadow Link fight in Ocarina of Time (NTSC 1.0).

Each episode loads a savestate at the start of the fight, then the agent plays it with a
small discrete action set while rewards are read from the game's RAM:

    observation  128x128 greyscale frame, shape (1, 128, 128), uint8
    action       MultiDiscrete([9, 3, 2, 2]) = [stick, attack, Z, R]
    reward       hits dealt/taken, win/death/timeout, small penalties for time,
                 facing away from Shadow Link, and wasted Z presses

RAM addresses and struct offsets come from the zeldaret/oot decompilation.
"""
import math
import struct

import gymnasium as gym
import numpy as np
import torch
import torchvision.transforms.v2.functional as F
from gymnasium.spaces import Box, MultiDiscrete

from mupen64 import Mupen64

# Timing
FRAME_SKIP = 3            # rendered frames per environment step
VI_PER_SECOND = 20        # frame callbacks per second of game time (OoT renders 20 fps on NTSC)
EPISODE_SECONDS = 180     # time limit: 3 minutes of game time
MAX_STEPS = EPISODE_SECONDS * VI_PER_SECOND // FRAME_SKIP  # = 1200 steps
N_STACK = 4               # frames stacked into one observation (VecFrameStack in train.py)

# Rewards
REWARD_HIT_DEALT = 2.0         # Shadow Link loses health
REWARD_HIT_TAKEN = -0.1        # Link loses health
REWARD_PER_STEP = -0.0008      # time pressure: -0.96 over a full 1200-step episode
REWARD_WIN = 10.0              # Shadow Link defeated
REWARD_DEATH = -3.0            # Link died
REWARD_TIMEOUT = -3.0          # time limit reached with nobody dead
REWARD_BAD_Z_PRESS = -0.01     # Z pressed while not locked on and facing away from him
REWARD_FACING_AWAY = -0.01     # every step Link faces away from Shadow Link
FACING_AWAY_DEGREES = 60       # "facing away" = Link's body points more than this far from him

# RAM addresses, OoT NTSC 1.0
LINK_HP_ADDR = 0x8011A600      # gSaveContext + 0x30, s16, 16 = 1 heart
LINK_MAX_HP_ADDR = 0x8011A5FE  # gSaveContext + 0x2E, s16, heart containers * 16
PLAY_STATE = 0x801C84A0        # PlayState
ACTOR_LISTS = PLAY_STATE + 0x1C24 + 0x0C  # actorCtx.actorLists[], 8 bytes each: {s32 length; Actor* head}
ACTORCAT_PLAYER = 2
ACTORCAT_BOSS = 9
PLAYER_LIST_HEAD = ACTOR_LISTS + ACTORCAT_PLAYER * 8 + 4
BOSS_LIST_HEAD = ACTOR_LISTS + ACTORCAT_BOSS * 8 + 4
ACTOR_EN_TORCH2 = 0x33         # actor id of Shadow Link (Dark Link)

# Offsets inside the Actor struct (checked against the game's own computed values)
ACTOR_ID_OFFSET = 0x000        # id, s16
ACTOR_POS_X = 0x024            # world.pos.x, f32 (z at +8)
ACTOR_HEALTH_OFFSET = 0x0AF    # colChkInfo.health, u8
ACTOR_FACING_YAW = 0x0B6       # shape.rot.y, s16: body direction (0 = +z, 0x4000 = +x)
ACTOR_IS_LOCKED_ON = 0x10C     # isLockedOn, u8: 1 while Link Z-targets this actor
ACTOR_NEXT_OFFSET = 0x124      # next actor in the same category list

# Starting health, written at every reset
START_HEARTS = 10
LINK_START_HP = START_HEARTS * 16
SHADOW_START_HP = LINK_START_HP >> 3  # the game's own rule: his health = Link's max health / 8

# Window grid layout for parallel envs (outer window size, including border and title bar)
WINDOW_COLUMNS = 5
WINDOW_WIDTH = 336
WINDOW_HEIGHT = 280

# Action group options -> buttons held (button names match mupen64.KEYS)
STICK = [
    set(),              # 0 neutral
    {"UP"},             # 1 up
    {"UP", "RIGHT"},    # 2 up-right
    {"RIGHT"},          # 3 right
    {"DOWN", "RIGHT"},  # 4 down-right
    {"DOWN"},           # 5 down
    {"DOWN", "LEFT"},   # 6 down-left
    {"LEFT"},           # 7 left
    {"UP", "LEFT"},     # 8 up-left
]
ATTACK = [
    set(),  # 0 nothing
    {"B"},  # 1 sword
    {"A"},  # 2 roll / jump / action
]


class ShadowLinkEnv(gym.Env):
    # One step per FRAME_SKIP rendered frames, so a video with one frame per step plays
    # at normal speed at this rate (20 / 3 steps per second of game time)
    metadata = {"render_modes": ["rgb_array"], "render_fps": VI_PER_SECOND / FRAME_SKIP}

    def __init__(self, rom_path, save_file, rank=0):
        """save_file: one savestate path, or a list of them; each episode then starts
        from a random one so the agent can't memorise a single opening.
        rank: env number, used to place this emulator's window in a grid."""
        self.render_mode = "rgb_array"
        self._last_frame = None  # raw full-size frame from the latest step/reset, for render()

        self.emu = Mupen64(core_path="mupen64/mupen64plus.dll",
                           video_path="mupen64/mupen64plus-video-rice.dll",
                           rsp_path="mupen64/mupen64plus-rsp-hle.dll",
                           input_path="mupen64/mupen64plus-input-sdl.dll")
        self.emu.PluginGetVersion()
        self.emu.init(rom_path, "mupen64", "./")
        self.save_files = [save_file] if isinstance(save_file, str) else list(save_file)

        col, row = rank % WINDOW_COLUMNS, rank // WINDOW_COLUMNS
        self.emu.move_window(col * WINDOW_WIDTH, row * WINDOW_HEIGHT, title=f"env {rank}")

        self.action_space = MultiDiscrete([9, 3, 2, 2])  # stick, attack, Z, R
        self.observation_space = Box(low=0, high=255, shape=(1, 128, 128), dtype=np.uint8)

        # Per-episode state, reset in reset()
        self.frame_counter = 0
        self.prev_shadow_hp = 0
        self.prev_link_hp = 0
        self.shadow_link = None  # address of Shadow Link's actor
        self.hits_dealt = 0
        self.hits_taken = 0
        self.prev_buttons = set()
        self.bad_z_presses = 0
        self.facing_away_steps = 0

    def step(self, action):
        buttons = self._action_to_controls(action)
        # Z-targeting is a toggle, so only the press (released -> pressed) matters.
        # A press while not locked on and facing away can't lock onto him: Link just
        # snaps to the camera direction. Unlocking (press while locked) is allowed.
        z_pressed = "Z" in buttons and "Z" not in self.prev_buttons
        bad_z_press = z_pressed and not self._locked_on() and self._facing_away()
        self.prev_buttons = buttons
        if bad_z_press:
            self.bad_z_presses += 1

        self.emu.input_buttons(buttons)
        for _ in range(FRAME_SKIP):
            frame = self.emu.get_frame()
        self._last_frame = frame
        self.frame_counter += 1

        link_hp = self.emu.read_s16(LINK_HP_ADDR)
        shadow_hp = self._shadow_link_hp()
        if shadow_hp is None:  # not spawned yet, nothing changed
            shadow_hp = self.prev_shadow_hp

        observation = self._process_frame(frame)

        # Facing after this step's frames ran (False until Shadow Link has spawned)
        facing_away = self._facing_away()
        self.facing_away_steps += facing_away

        reward = REWARD_PER_STEP
        if facing_away:
            reward += REWARD_FACING_AWAY
        if bad_z_press:
            reward += REWARD_BAD_Z_PRESS
        if shadow_hp < self.prev_shadow_hp:
            reward += REWARD_HIT_DEALT
            self.hits_dealt += 1
        if link_hp < self.prev_link_hp:
            reward += REWARD_HIT_TAKEN
            self.hits_taken += 1

        self.prev_link_hp = link_hp
        self.prev_shadow_hp = shadow_hp

        terminated = False
        won = False
        if link_hp <= 0:
            reward += REWARD_DEATH
            terminated = True
        elif self.shadow_link is not None and shadow_hp <= 0:
            reward += REWARD_WIN
            terminated = True
            won = True

        # The time limit counts as a real ending (terminated, not truncated): running out
        # the clock is part of the task and carries its own penalty. Only applies if the
        # fight didn't already end on this same step.
        if not terminated and self.frame_counter >= MAX_STEPS:
            reward += REWARD_TIMEOUT
            terminated = True
        truncated = False

        # Per-episode stats; Monitor copies these into the episode summary when it ends
        info = {"hits_dealt": self.hits_dealt, "hits_taken": self.hits_taken, "won": int(won),
                "bad_z_presses": self.bad_z_presses,
                "facing_away_fraction": self.facing_away_steps / self.frame_counter}
        return observation, reward, terminated, truncated, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)

        self.emu.input_buttons(set())
        # np_random is Gymnasium's per-env generator, so each worker gets its own sequence
        start = int(self.np_random.integers(len(self.save_files)))
        self.emu.load_savestate(self.save_files[start])
        # The load happens at the next frame boundary, so step past it
        self.emu.get_frame()
        frame = self.emu.get_frame()
        self._last_frame = frame

        # Full health for Link (Shadow Link gets his in _shadow_link_hp when he's found)
        self.emu.write_s16(LINK_MAX_HP_ADDR, LINK_START_HP)
        self.emu.write_s16(LINK_HP_ADDR, LINK_START_HP)

        self.frame_counter = 0
        self.hits_dealt = 0
        self.hits_taken = 0
        self.facing_away_steps = 0
        self.prev_buttons = set()  # input_buttons(set()) above released every button
        self.bad_z_presses = 0
        self.shadow_link = None
        self.prev_link_hp = self.emu.read_s16(LINK_HP_ADDR)
        self.prev_shadow_hp = self._shadow_link_hp() or 0

        return self._process_frame(frame), {}

    def render(self):
        """Latest full-size frame as an (H, W, 3) RGB uint8 array, for videos."""
        if self._last_frame is None:
            return None
        width, height = self.emu.width.value, self.emu.height.value
        return np.frombuffer(self._last_frame, np.uint8).reshape(height, width, 3)[::-1].copy()

    def _find_shadow_link(self):
        """Walk the boss actor list and return Shadow Link's actor address, or None."""
        actor = self.emu.read_u32(BOSS_LIST_HEAD)
        while actor:
            if self.emu.read_s16(actor + ACTOR_ID_OFFSET) == ACTOR_EN_TORCH2:
                return actor
            actor = self.emu.read_u32(actor + ACTOR_NEXT_OFFSET)
        return None

    def _shadow_link_hp(self):
        """Shadow Link's health, or None if he hasn't spawned yet."""
        if self.shadow_link is None:
            self.shadow_link = self._find_shadow_link()
            if self.shadow_link is None:
                return None
            # First time we see him this episode: give him full health
            self.emu.write_u8(self.shadow_link + ACTOR_HEALTH_OFFSET, SHADOW_START_HP)
        return self.emu.read_u8(self.shadow_link + ACTOR_HEALTH_OFFSET)

    def _read_f32(self, addr):
        return struct.unpack("<f", self.emu.read_u32(addr).to_bytes(4, "little"))[0]

    def _locked_on(self):
        """True while Link is Z-targeting Shadow Link."""
        return self.shadow_link is not None and self.emu.read_u8(self.shadow_link + ACTOR_IS_LOCKED_ON) != 0

    def _facing_away(self):
        """True if Link's body points more than FACING_AWAY_DEGREES away from Shadow Link."""
        angle = self._facing_angle()
        return angle is not None and angle > FACING_AWAY_DEGREES

    def _facing_angle(self):
        """Degrees between where Link's body points and the direction to Shadow Link
        (0 = straight at him, 180 = back to him), or None before he has spawned."""
        link = self.emu.read_u32(PLAYER_LIST_HEAD)
        if not link or self.shadow_link is None:
            return None
        dx = self._read_f32(self.shadow_link + ACTOR_POS_X) - self._read_f32(link + ACTOR_POS_X)
        dz = self._read_f32(self.shadow_link + ACTOR_POS_X + 8) - self._read_f32(link + ACTOR_POS_X + 8)
        # Same convention as the game's Math_Vec3f_Yaw: 0 = +z, 0x4000 = +x
        yaw_to_shadow = int(math.atan2(dx, dz) / math.pi * 0x8000) & 0xFFFF
        facing = self.emu.read_u16(link + ACTOR_FACING_YAW)
        diff = (facing - yaw_to_shadow) & 0xFFFF
        diff = min(diff, 0x10000 - diff)  # 0..0x8000, 0x8000 = 180 degrees
        return diff * 360 / 0x10000

    def _process_frame(self, frame):
        """Raw RGB frame -> (1, 128, 128) greyscale uint8."""
        width, height = self.emu.width.value, self.emu.height.value
        img = np.frombuffer(frame, np.uint8).reshape(height, width, 3)[::-1]  # OpenGL rows are bottom-up
        tensor = torch.from_numpy(img.copy()).permute(2, 0, 1)
        small = F.resize(tensor, [128, 128], antialias=True)
        return F.rgb_to_grayscale(small).numpy()

    def _action_to_controls(self, action):
        """Convert a MultiDiscrete action [stick, attack, z, r] into the set of buttons to hold."""
        stick, attack, z, r = action
        buttons = STICK[stick] | ATTACK[attack]
        if z:
            buttons.add("Z")
        if r:
            buttons.add("R")
        return buttons
