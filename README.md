# mupen env

A Python wrapper around the [Mupen64Plus](https://mupen64plus.org/) Nintendo 64 emulator, made for
building reinforcement learning environments.

It lets a Python program play an N64 game one frame at a time: send controller input, advance a
frame, look at the screen, and read the game's memory to work out rewards.

## Features

- **Frame-by-frame control**: the game only advances when your code asks for the next frame
- **Screen capture** of every frame
- **Controller input** from Python
- **Memory reads and writes**, for rewards and game state
- **Savestates**, to reset episodes to a fixed point
- **Fast**: runs unthrottled, as fast as your CPU allows
- **Parallel**: run many emulators at once, one per process

The whole wrapper is one file, `mupen64.py`.

## Requirements

- Windows, 64-bit
- Python 3.11
- `pip install numpy pillow`

ROMs are not included. Use a dump of a cartridge you own.

The emulator itself is bundled in `mupen64/`, and its settings (window size, controller mapping)
are in `mupen64plus.cfg`.

## Quick start

```python
from mupen64 import Mupen64

emu = Mupen64(core_path="mupen64/mupen64plus.dll",
              video_path="mupen64/mupen64plus-video-rice.dll",
              rsp_path="mupen64/mupen64plus-rsp-hle.dll",
              input_path="mupen64/mupen64plus-input-sdl.dll")
emu.PluginGetVersion()                        # required once, before init()
emu.init("path/to/game.z64", "mupen64", "./")

emu.load_savestate("path/to/state.st0")       # start from a saved moment

while True:
    emu.input_buttons({"A", "UP"})            # hold these buttons
    frame = emu.get_frame()                   # advance one frame, get the screen
    value = emu.read_u8(0x80123456)           # read the game's memory
```

## Main functions

| Function | Does |
|---|---|
| `PluginGetVersion()` | Read the emulator and plugin versions. **Must be called at least once before `init()`** |
| `init(rom, data_folder, config_folder)` | Start the emulator with a game |
| `get_frame()` | Advance one frame and return the screen |
| `input_buttons(buttons)` | Hold exactly these buttons |
| `load_savestate(path)` | Jump to a saved moment |
| `read_u8 / read_u16 / read_s16 / read_u32(address)` | Read the game's memory |
| `write_u8 / write_s16(address, value)` | Change the game's memory |
| `move_window(x, y, title)` | Move the emulator window, handy with many instances |

## Making savestates

Play the game by hand with the bundled emulator frontend and press **F5** at the moment you want
episodes to start from:

```
mupen64\mupen64plus-ui-console.exe --configdir play_config --datadir mupen64 --plugindir mupen64 --gfx mupen64plus-video-rice.dll game.z64
```

## Running many emulators

Each process can run one emulator, so parallel environments use one process each, for example with
Stable-Baselines3's `SubprocVecEnv`.

## Example

The `oot/` folder is an example of a full reinforcement learning setup built on this wrapper:

- `oot/env.py`: a [Gymnasium](https://gymnasium.farama.org/) environment
- `oot/train.py`: training with [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) PPO,
  with several emulators in parallel, checkpoints and videos of the agent
- `oot/play.py`: watch a trained agent play

It needs a few more packages:

```
pip install gymnasium stable-baselines3 torch torchvision opencv-python tensorboard
```

and a ROM and savestates of your own. Run it from the project root, e.g. `python -m oot.train`.

## Limitations

- Windows only
- One emulator per process
- The analog stick works like a digital one (full tilt in 8 directions)
- No headless mode: each emulator opens a window

## License

The bundled Mupen64Plus binaries are distributed under the GNU GPL. See `mupen64/LICENSES.txt`.
