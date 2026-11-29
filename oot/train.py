"""Train a PPO agent on the Shadow Link fight, with one emulator per worker process.

    python -m oot.train

Run from the project root. Checkpoints go to oot/checkpoints/<RUN_NAME>/, videos of the
agent to oot/videos/<RUN_NAME>/, TensorBoard logs to oot/runs/. Running again with the
same RUN_NAME resumes from that run's newest checkpoint; Ctrl+C saves before exiting.
"""
import glob
import os
import re

import cv2
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack

from oot.env import N_STACK, ShadowLinkEnv

ROM_PATH = "oot/Legend of Zelda, The - Ocarina of Time (USA).z64"
# Each episode starts from a random one of these savestates
SAVE_FILES = [
    "oot/save_files/Shadow_Link_Fight.st1",
    "oot/save_files/Shadow_Link_Fight2.st1",
    "oot/save_files/Shadow_Link_Fight3.st1",
    "oot/save_files/Shadow_Link_Fight4.st1",
]

RUN_NAME = "v4"  # new name = fresh run with its own checkpoints; same name = resume it
CHECKPOINTS_PATH = f"oot/checkpoints/{RUN_NAME}"
VIDEOS_PATH = f"oot/videos/{RUN_NAME}"
TENSORBOARD_PATH = "oot/runs"
RESUME = True                  # continue from this run's newest checkpoint if there is one
N_ENVS = 15                    # one emulator per process
TOTAL_TIMESTEPS = 20_000_000   # target for the whole run, across all resumes
CHECKPOINT_EVERY_EPISODES = 250  # save (and record a video) every this many finished episodes
EPISODE_STATS = ("hits_dealt", "hits_taken", "won", "bad_z_presses", "facing_away_fraction")
VIDEO_FPS = ShadowLinkEnv.metadata["render_fps"]  # one frame per step = normal game speed


class CheckpointWithVideoCallback(BaseCallback):
    """Save a checkpoint every `save_every_episodes` finished episodes and record a video after each.

    SB3's CheckpointCallback counts steps, so this counts episodes instead: an episode
    ends on a win, a loss or the time limit, in any of the envs. Checkpoints use the
    same "<prefix>_<steps>_steps.zip" names as CheckpointCallback, so resuming still works.

    After a checkpoint, it waits for env 0's current episode to end, then records env 0's
    next full episode. It also logs the per-episode stats in EPISODE_STATS to TensorBoard.
    """

    def __init__(self, save_every_episodes, save_path, name_prefix="ppo_shadow_link",
                 video_path=VIDEOS_PATH, verbose=0):
        super().__init__(verbose)
        self.save_every_episodes = save_every_episodes
        self.save_path = save_path
        self.name_prefix = name_prefix
        self.video_path = video_path
        self.episodes = 0
        self.next_save = save_every_episodes
        self.state = "idle"   # idle -> waiting (for env 0's episode to end) -> recording
        self.writer = None
        self.file = None

    def _init_callback(self):
        os.makedirs(self.save_path, exist_ok=True)
        os.makedirs(self.video_path, exist_ok=True)

    def _on_step(self):
        dones = self.locals["dones"]
        self.episodes += int(np.sum(dones))

        # Per-episode stats: averaged over the episodes that ended since the last log line
        for info in self.locals["infos"]:
            episode = info.get("episode")
            if episode:
                for key in EPISODE_STATS:
                    self.logger.record_mean(f"episode/{key}", episode[key])

        if self.episodes >= self.next_save:
            self.next_save += self.save_every_episodes
            self.save_now(f"checkpoint after {self.episodes} episodes")
            if self.state == "idle":
                self.state = "waiting"
                self.file = os.path.join(self.video_path,
                                         f"{self.name_prefix}_{self.num_timesteps}_steps.mp4")

        env0_done = bool(dones[0])
        if self.state == "recording":
            if env0_done:
                # The final frame of the episode is lost to SB3's auto-reset, so stop here
                self.stop_recording()
            else:
                self._write_frame()
        elif self.state == "waiting" and env0_done:
            # env 0 was just reset: its next frame is the start of a fresh fight
            self.state = "recording"
            self._write_frame()
        return True

    def save_now(self, reason, model=None):
        """Save the model under the checkpoint naming scheme, so resuming picks it up.
        `model` is for saving from outside training, before the callback has been set up."""
        model = model or self.model
        path = os.path.join(self.save_path, f"{self.name_prefix}_{model.num_timesteps}_steps")
        model.save(path)
        if self.verbose:
            print(f"{reason}: {path}.zip")

    def stop_recording(self):
        """Finish the video in progress, if any, so the file isn't left corrupt."""
        if self.writer is not None:
            self.writer.release()
            if self.verbose:
                print(f"video saved: {self.file}")
        self.writer = None
        self.state = "idle"

    def _write_frame(self):
        frame = self.training_env.env_method("render", indices=0)[0]  # (H, W, 3) RGB
        if frame is None:
            return
        if self.writer is None:
            height, width = frame.shape[:2]
            self.writer = cv2.VideoWriter(self.file, cv2.VideoWriter_fourcc(*"mp4v"),
                                          VIDEO_FPS, (width, height))
        self.writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def _on_training_end(self):
        self.stop_recording()  # keep a partial video if training stops mid-recording


def make_env(rank):
    """Factory for SubprocVecEnv. Monitor records episode reward/length for TensorBoard,
    plus the EPISODE_STATS keys from the final step's info."""
    def _init():
        return Monitor(ShadowLinkEnv(ROM_PATH, SAVE_FILES, rank=rank), info_keywords=EPISODE_STATS)
    return _init


def latest_checkpoint():
    """Path of this run's checkpoint with the most steps, or None if there are none."""
    def steps(path):
        match = re.search(r"_(\d+)_steps\.zip$", path)
        return int(match.group(1)) if match else -1

    paths = glob.glob(os.path.join(CHECKPOINTS_PATH, "*.zip"))
    return max(paths, key=steps) if paths else None


# Required on Windows: every worker process re-imports this file, and without the
# guard each of them would start its own set of workers.
if __name__ == "__main__":
    env = SubprocVecEnv([make_env(i) for i in range(N_ENVS)])
    env = VecFrameStack(env, n_stack=N_STACK, channels_order="first")

    checkpoint_path = latest_checkpoint() if RESUME else None
    if checkpoint_path:
        # Weights, optimizer state and the step counter all come back from the .zip;
        # the other PPO settings are the ones the checkpoint was created with
        model = PPO.load(checkpoint_path, env=env, tensorboard_log=TENSORBOARD_PATH,
                         learning_rate=1.5e-4)
        print(f"resuming from {checkpoint_path} at {model.num_timesteps} steps")
    else:
        model = PPO(
            "CnnPolicy", env,
            n_steps=2400,          # steps per env per update (x N_ENVS in total)
            batch_size=36000,      # minibatch size
            learning_rate=1e-4,
            target_kl=0.03,        # stop an update early if the policy moves too far
            ent_coef=0.01,         # keep exploring instead of locking in early
            gamma=0.997,
            policy_kwargs=dict(share_features_extractor=False),  # separate CNNs for policy and value
            verbose=1,
            tensorboard_log=TENSORBOARD_PATH,
        )
        print("starting a new run")

    checkpoint = CheckpointWithVideoCallback(save_every_episodes=CHECKPOINT_EVERY_EPISODES,
                                             save_path=CHECKPOINTS_PATH,
                                             name_prefix="ppo_shadow_link", verbose=1)

    # With reset_num_timesteps=False, learn() trains this many *more* steps,
    # so only ask for what's left to reach TOTAL_TIMESTEPS
    remaining = TOTAL_TIMESTEPS - model.num_timesteps
    try:
        model.learn(total_timesteps=remaining, progress_bar=True, callback=checkpoint,
                    tb_log_name=RUN_NAME, reset_num_timesteps=False)
    except (KeyboardInterrupt, EOFError, BrokenPipeError, ConnectionResetError):
        # Ctrl+C. On Windows it also reaches the workers, so the main process may see
        # a broken pipe from a dead worker instead of the KeyboardInterrupt itself.
        checkpoint.save_now("\ninterrupted, saved", model)
        checkpoint.stop_recording()
    except Exception:
        # Any other crash: save first, then re-raise so the real error is still shown
        checkpoint.save_now("\ncrashed, saved", model)
        checkpoint.stop_recording()
        raise
    else:
        model.save("ppo_shadow_link")

    try:
        env.close()
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass  # workers already exited because of Ctrl+C
