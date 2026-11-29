# Example: an agent that fights Shadow Link

This folder is an example of using **mupen env** for reinforcement learning. A PPO agent learns
the Shadow Link (Dark Link) fight in *The Legend of Zelda: Ocarina of Time*, from pixels only,
with rewards read from the game's memory.

## Progression

The same fight played by checkpoints from different points in training. Click a preview for the
full video.

| 56,860 steps | 3,016,540 steps | 7,435,875 steps |
|:---:|:---:|:---:|
| [![56,860 steps](videos/v3/ppo_shadow_link_56860_steps.gif)](videos/v3/ppo_shadow_link_56860_steps_30fps.mp4) | [![3,016,540 steps](videos/v3/ppo_shadow_link_3016540_steps.gif)](videos/v3/ppo_shadow_link_3016540_steps_30fps.mp4) | [![7,435,875 steps](videos/v3/ppo_shadow_link_7435875_steps.gif)](videos/v3/ppo_shadow_link_7435875_steps_30fps.mp4) |
| Early in training (first 20 s) | Mid training (first 20 s) | Full fight. Around this point it won every training fight, with ~10 hits dealt for ~5.5 taken, by cheesing it (see below) |

## Pretrained checkpoints

The checkpoints from the videos are in `oot/checkpoints/`, so you can watch them without training:

```
python oot/play.py oot/checkpoints/ppo_shadow_link_7435875_steps.zip
```

| Checkpoint | |
|---|---|
| `ppo_shadow_link_56860_steps.zip` | Early in training |
| `ppo_shadow_link_1786650_steps.zip` | |
| `ppo_shadow_link_3016540_steps.zip` | Mid training |
| `ppo_shadow_link_7435875_steps.zip` | Wins consistently, by staying locked on while facing the other way |

They're stored with [Git LFS](https://git-lfs.com/) because of their size, so install it before
cloning (`git lfs install`), or the `.zip` files will only be small pointer files. Each was trained
under an earlier version of the rewards, but they all take the same input and actions as the
current environment.

## Files

| File | |
|---|---|
| `env.py` | The Gymnasium environment |
| `train.py` | PPO training, 15 emulators in parallel |
| `play.py` | Watch a checkpoint play at normal speed, with hits, damage and facing printed live |

Run them from the project root:

```
python -m oot.train
python oot/play.py oot/checkpoints/<run>/<checkpoint>.zip
```

**Not included:** the ROM (*Ocarina of Time*, USA, NTSC 1.0) and the savestates. Make savestates
yourself, standing in Shadow Link's room right as the fight starts (see the main README), and put
them in `oot/save_files/`.

## The environment

| | |
|---|---|
| **Observation** | 128×128 greyscale frame, 4 frames stacked: shape `(4, 128, 128)` |
| **Action** | `MultiDiscrete([9, 3, 2, 2])`: stick (neutral + 8 directions), attack (none / B / A), Z, R |
| **Step** | 3 rendered frames, buttons held throughout |
| **Episode** | Ends when Link or Shadow Link dies, or after 3 minutes of game time (1,200 steps) |
| **Reset** | A random one of 4 savestates; both health bars refilled |

The fight is reset to 10 hearts for Link, and Shadow Link gets the health the game itself would
give him for that (max health ÷ 8).

### Rewards

| Event | Reward |
|---|---|
| Hit Shadow Link | +2 |
| Got hit | −0.1 |
| Won the fight | +10 |
| Died | −3 |
| Time ran out | −3 |
| Every step | −0.0008 |
| Every step facing away from Shadow Link (> 60°) | −0.01 |
| Pressed Z while facing away and not locked on | −0.01 |

The balance deliberately favours attacking over defending: a hit is worth 20 hits taken.

### Reading the game

Everything comes from RAM, using addresses and struct offsets from the
[zeldaret/oot](https://github.com/zeldaret/oot) decompilation:

| Value | Where |
|---|---|
| Link's health | `gSaveContext` health field, 16 = one heart |
| Shadow Link's health | His actor's `colChkInfo.health`. He's found by walking the game's boss actor list for actor id `0x33` |
| Positions | Each actor's `world.pos` |
| Which way Link faces | Link's actor `shape.rot.y` |
| Lock-on | Shadow Link's actor `isLockedOn` flag |

"Facing" is the angle between the way Link's body points and the direction to Shadow Link,
calculated the same way as the game's own yaw function. It was checked against the game's own
precomputed values (distance and angle to the player) before being used in rewards.

## Training

PPO from Stable-Baselines3 with a CNN policy. Separate networks for the policy and the value
estimate, because the value loss can be large and would otherwise disturb the policy's features.

| Setting | Value |
|---|---|
| Parallel emulators | 15 (one process each) |
| Steps per env per update | 512 |
| Minibatch | 1,536 |
| Epochs per update | 4 |
| Learning rate | 1e-4 to 1.5e-4 |
| Clip range | 0.1 |
| Target KL | 0.03 |
| Entropy coefficient | 0.01 |
| Discount (γ) | 0.997 |

The training script saves a checkpoint every 250 finished episodes and records one of the
emulators playing a full fight after each save. Ctrl+C saves before exiting, and running it again
resumes from the newest checkpoint. Besides reward and episode length, TensorBoard shows hits dealt
and taken, win rate, wasted Z presses and the share of time spent facing away.

Throughput is about 150 to 175 environment steps per second in total on an i7-12700K with an
RTX 3050. 20 emulators was slower than 10: past a point, more emulators just compete for the CPU.

## Lessons from the reward design

The reward went through several versions. Each fix came from watching what the agent actually did:

- **Keeping its distance.** With equal rewards for dealing and taking hits, the safest behaviour
  was to stay away from Shadow Link and run out the clock. The fix was making hits worth far more
  than damage taken, and penalising timeouts.
- **Unstable updates.** With Stable-Baselines3's default PPO settings, each update changed the
  policy so much (approx KL around 0.4) that the reward swung up and down without improving.
  A smaller learning rate, fewer epochs, a tighter clip range and `target_kl` fixed that.
- **Z-targeting is a toggle.** In the default game setting, Z locks on with one press and unlocks
  with the next. The agent kept toggling it, often facing the wrong way. A small penalty for
  pressing Z when there's nothing in front to lock onto fixed that, while still allowing unlocking.
- **The cheese: locked on, facing the other way.** The winning agent stays Z-locked while facing
  the opposite direction from Shadow Link and keeps swinging, hitting him at the start of his own
  swing. It wins every fight this way, but not by fighting the way a player would. The per-step
  facing penalty is there to discourage it.
- **Memorising the start.** The emulator is deterministic, so one savestate means every episode
  starts identically. Starting from a random one of several savestates made the opening vary.
