"""
Wrapper for the mupen64 dll
Make a class that load the dll, start core, load rom, expose frame stepping, and memory reading.
Expose function for accepting user inputs
expose function for loading a save file
expose function for grabbing frame buffer
"""
import ctypes
import ctypes.wintypes as wt
from pprint import pprint
import os
import threading
import numpy as np
from PIL import Image

# Commands https://mupen64plus.org/wiki/index.php/Mupen64Plus_v2.0_headers#m64p_types.h
M64CMD_ROM_OPEN           = 1
M64CMD_EXECUTE            = 5
M64CMD_CORE_STATE_QUERY   = 9
M64CMD_STATE_LOAD         = 10
M64CMD_SEND_SDL_KEYDOWN   = 13
M64CMD_SEND_SDL_KEYUP     = 14
M64CMD_SET_FRAME_CALLBACK = 15
M64CMD_CORE_STATE_SET     = 17

# Core states https://mupen64plus.org/wiki/index.php/Mupen64Plus_v2.0_headers#m64p_types.h
M64CORE_VIDEO_MODE    = 2
M64CORE_SPEED_LIMITER = 5
M64CORE_VIDEO_SIZE    = 6

# N64 button -> SDL2 scancode (numpad keys). SEND_SDL_KEYDOWN takes SDL2 scancodes;
# the input plugin converts the SDL 1.2 numbers in mupen64plus.cfg's key(...) to these.
KEYS = {
    "A":       98,  # KP 0  (cfg key(256))
    "B":       89,  # KP 1  (cfg key(257))
    "Z":       90,  # KP 2  (cfg key(258))
    "R":       91,  # KP 3  (cfg key(259))
    "START":   92,  # KP 4  (cfg key(260))
    "C_UP":    93,  # KP 5  (cfg key(261))
    "C_DOWN":  94,  # KP 6  (cfg key(262))
    "C_LEFT":  95,  # KP 7  (cfg key(263))
    "C_RIGHT": 96,  # KP 8  (cfg key(264))
    "LEFT":    97,  # KP 9  (cfg key(265))
    "RIGHT":   99,  # KP .  (cfg key(266))
    "UP":      84,  # KP /  (cfg key(267))
    "DOWN":    85,  # KP *  (cfg key(268))
}


class BUTTONS(ctypes.Structure):
    _fields_ = [("buttons", ctypes.c_uint16), ("X", ctypes.c_int8), ("Y", ctypes.c_int8)]

class Mupen64:
    def __init__(self, core_path, video_path, rsp_path, input_path):
        self.core = ctypes.CDLL(core_path)
        self.video = ctypes.CDLL(video_path)
        self.rsp = ctypes.CDLL(rsp_path)
        self.input = ctypes.CDLL(input_path)

        self.plugin_metadata = None

        self.width = None
        self.height = None
        self.frame_callback = ctypes.CFUNCTYPE(None, ctypes.c_uint8)
        self.frame = None # ctypes.create_string_buffer(WIDTH * HEIGHT)

        self._held = set()

        self.ram = None

    def PluginGetVersion(self):
        if self.plugin_metadata != None:
            return self.plugin_metadata
        
        # Dict of the plugins and core infos
        metadatas = {}

        plugin_type = ctypes.c_int()
        version = ctypes.c_int()
        api_version = ctypes.c_int()
        caps = ctypes.c_int()
        name = ctypes.c_char_p()

        err = self.core.PluginGetVersion(
            ctypes.byref(plugin_type), ctypes.byref(version),
            ctypes.byref(api_version),
            ctypes.byref(name), ctypes.byref(caps))

        metadatas['core'] = {
            "plugin_type": plugin_type.value, "version": version.value, "api_version": api_version.value, 
            "name": name.value.decode() if name.value else None, "caps": caps.value
        }

        err = self.video.PluginGetVersion(
            ctypes.byref(plugin_type), ctypes.byref(version),
            ctypes.byref(api_version),
            ctypes.byref(name), ctypes.byref(caps))

        metadatas['video'] = {
            "plugin_type": plugin_type.value, "version": version.value, "api_version": api_version.value, 
            "name": name.value.decode() if name.value else None, "caps": caps.value
        }

        err = self.rsp.PluginGetVersion(
            ctypes.byref(plugin_type), ctypes.byref(version),
            ctypes.byref(api_version),
            ctypes.byref(name), ctypes.byref(caps))

        metadatas['rsp'] = {
            "plugin_type": plugin_type.value, "version": version.value, "api_version": api_version.value, 
            "name": name.value.decode() if name.value else None, "caps": caps.value
        }

        if self.input != None:
            err = self.input.PluginGetVersion(
                ctypes.byref(plugin_type), ctypes.byref(version),
                ctypes.byref(api_version),
                ctypes.byref(name), ctypes.byref(caps))

            metadatas['input'] = {
                "plugin_type": plugin_type.value, "version": version.value, "api_version": api_version.value, 
                "name": name.value.decode() if name.value else None, "caps": caps.value
            }

        self.plugin_metadata = metadatas

        return metadatas
    
    def init(self, rom_path, data_path, config_path):
        # Load the core and the plugins
        # Make input optional for now. Adio is optional too
        if err := self.core.CoreStartup(self.plugin_metadata['core']['version'], config_path.encode(), data_path.encode(), None, None, None, None):
            raise RuntimeError(f"core CoreStartup failed with error code {err}")
        
        if err := self.video.PluginStartup(ctypes.c_void_p(self.core._handle), None, None):
            raise RuntimeError(f"video PluginStartup failed with error code {err}")
        
        if err := self.rsp.PluginStartup(ctypes.c_void_p(self.core._handle), None, None):
            raise RuntimeError(f"rsp PluginStartup failed with error code {err}")

        if err := self.input.PluginStartup(ctypes.c_void_p(self.core._handle), None, None):
            raise RuntimeError(f"input PluginStartup failed with error code {err}")


        # Load Roam
        size = os.path.getsize(rom_path)
        buffer = ctypes.create_string_buffer(size)
        with open(rom_path, 'rb') as f:
            f.readinto(buffer)

        if err := self.core.CoreDoCommand(M64CMD_ROM_OPEN, size, buffer):
            raise RuntimeError(f"core CoreDoCommand failed with error code {err}")


        # Attach Plugins
        if err := self.core.CoreAttachPlugin(self.plugin_metadata['video']['plugin_type'], ctypes.c_void_p(self.video._handle)):
            raise RuntimeError(f"core CoreAttachPlugin video failed with error code {err}")

        if err := self.core.CoreAttachPlugin(self.plugin_metadata['input']['plugin_type'], ctypes.c_void_p(self.input._handle)):
            raise RuntimeError(f"core CoreAttachPlugin input failed with error code {err}")

        if err := self.core.CoreAttachPlugin(self.plugin_metadata['rsp']['plugin_type'], ctypes.c_void_p(self.rsp._handle)):
            raise RuntimeError(f"core CoreAttachPlugin rsp failed with error code {err}")

        # Frame fetching and Multithreading stuff for framestepping
        self._resume = threading.Event() # Pause emulator until a frame is fetched
        self._ready = threading.Event() # New frame is ready
        self.frame_callback = ctypes.CFUNCTYPE(None, ctypes.c_uint)(self._on_frame)
        self.core.CoreDoCommand(M64CMD_SET_FRAME_CALLBACK, 0, self.frame_callback)


        # Run the emulator
        self.emu_thread = threading.Thread(target=self.core.CoreDoCommand, args=(M64CMD_EXECUTE, 0, None), daemon=True)
        self.emu_thread.start()
        self._ready.wait()

        # Unlock the fps cap and
        self.core.CoreDoCommand(M64CMD_CORE_STATE_SET, M64CORE_SPEED_LIMITER, ctypes.byref(ctypes.c_int(0)))

        # For memory reading.
        self.core.DebugMemGetPointer.restype = ctypes.c_void_p
        self.core.DebugMemGetPointer.argtypes = [ctypes.c_int]
        ptr = self.core.DebugMemGetPointer(1)
        self.ram = (ctypes.c_uint8 * 0x800000).from_address(ptr)

        print("============================ Init Done ============================\n")

    def _on_frame(self, FrameIndex):
        if not self.width and not self.height:
            self.width = ctypes.c_int()
            self.height = ctypes.c_int()
            self.video.ReadScreen2(None, ctypes.byref(self.width), ctypes.byref(self.height), 1)
            self.frame = ctypes.create_string_buffer(3 * self.width.value * self.height.value) # RGB * WIDTH * HEIHT

        self.video.ReadScreen2(self.frame, ctypes.byref(self.width), ctypes.byref(self.height), 1)

        self._ready.set()      # tell main: frame ready
        self._resume.wait()    # pause here, right after this frame
        self._resume.clear()

    def get_frame(self):
        self._ready.clear()
        self._resume.set()
        self._ready.wait()
        return self.frame.raw

    def input_buttons(self, buttons):
        """Hold exactly these buttons; everything else is released."""
        buttons = set(buttons)
        for b in buttons - self._held:
            self.core.CoreDoCommand(M64CMD_SEND_SDL_KEYDOWN, KEYS[b], None)
        for b in self._held - buttons:
            self.core.CoreDoCommand(M64CMD_SEND_SDL_KEYUP, KEYS[b], None)
        self._held = buttons

    def load_savestate(self, save_path):
        if err := self.core.CoreDoCommand(M64CMD_STATE_LOAD, 0, ctypes.c_char_p(save_path.encode())):
            raise RuntimeError(f"core CoreAttachPlugin input failed with error code {err}")

    # RDRAM is stored as native (little-endian) 32-bit words, so smaller
    # reads need the address XORed to find the right bytes inside the word.
    def move_window(self, x, y, title=None):
        """Move this process's emulator window to (x, y) on screen (Windows only).

        Only touches windows owned by this process, so each worker moves its own.
        Call after init(), once the first frame has created the window.

        Runs in a background thread: SetWindowPos/SetWindowTextW wait for the window's
        thread (the emulator thread) to answer, and that thread is paused in _on_frame
        between steps. Calling them here directly would deadlock. In the background
        they simply finish once the emulator runs its next frame.
        """
        threading.Thread(target=self._move_window, args=(x, y, title), daemon=True).start()

    def _move_window(self, x, y, title):
        user32 = ctypes.windll.user32
        WNDENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        SWP_NOSIZE, SWP_NOZORDER, SWP_NOACTIVATE = 0x0001, 0x0004, 0x0010

        pid = os.getpid()
        found = []

        def callback(hwnd, _):
            owner = wt.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
            if owner.value == pid and user32.IsWindowVisible(hwnd):
                found.append(hwnd)
            return True

        user32.EnumWindows(WNDENUMPROC(callback), 0)
        for hwnd in found:
            # NOACTIVATE: don't give the window focus, so real key presses can't leak in
            user32.SetWindowPos(hwnd, None, x, y, 0, 0, SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE)
            if title:
                user32.SetWindowTextW(hwnd, title)

    def read_u32(self, addr):
        ptr = addr & 0x1FFFFFFF
        return int.from_bytes(bytes(self.ram[ptr:ptr+4]), "little")

    def read_u16(self, addr):
        ptr = (addr & 0x1FFFFFFF) ^ 2
        return int.from_bytes(bytes(self.ram[ptr:ptr+2]), "little")

    def read_s16(self, addr):
        value = self.read_u16(addr)
        return value - 0x10000 if value & 0x8000 else value

    def read_u8(self, addr):
        return self.ram[(addr & 0x1FFFFFFF) ^ 3]

    def write_s16(self, addr, value):
        ptr = (addr & 0x1FFFFFFF) ^ 2
        self.ram[ptr:ptr+2] = (value & 0xFFFF).to_bytes(2, "little")

    def write_u8(self, addr, value):
        self.ram[(addr & 0x1FFFFFFF) ^ 3] = value & 0xFF

    def read_controller(self):
        keys = BUTTONS()
        self.input.GetKeys(0, ctypes.byref(keys))
        return hex(keys.buttons), keys.X, keys.Y