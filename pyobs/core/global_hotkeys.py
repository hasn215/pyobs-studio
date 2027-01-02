"""OS-level Global Hotkeys for Studio One (works inside fullscreen games without Admin rights).

Uses native Windows `user32.RegisterHotKey` on a lightweight dedicated Win32 message-loop
thread (zero low-level keyboard hooks, so anti-cheats and antivirus stay happy).
Safely parses Qt shortcut strings like "Ctrl+F10", "Ctrl+Shift+R", "Alt+Numpad 1", "F8".
"""

from __future__ import annotations

import os
import threading
from typing import Callable, Dict, List, Optional, Tuple

# Windows RegisterHotKey modifier flags
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

WM_HOTKEY = 0x0312
WM_QUIT = 0x0012

# Standard Win32 Virtual-Key code table
_VK_MAP: Dict[str, int] = {
    **{f"f{i}": 0x70 + (i - 1) for i in range(1, 25)},
    **{chr(c): c - 32 for c in range(ord("a"), ord("z") + 1)},
    **{str(d): 0x30 + d for d in range(10)},
    **{f"numpad{d}": 0x60 + d for d in range(10)},
    **{f"num{d}": 0x60 + d for d in range(10)},
    "space": 0x20,
    "return": 0x0D,
    "enter": 0x0D,
    "tab": 0x09,
    "backspace": 0x08,
    "escape": 0x1B,
    "esc": 0x1B,
    "insert": 0x2D,
    "ins": 0x2D,
    "delete": 0x2E,
    "del": 0x2E,
    "home": 0x24,
    "end": 0x23,
    "pgup": 0x21,
    "pageup": 0x21,
    "pgdown": 0x22,
    "pagedown": 0x22,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "pause": 0x13,
    "print": 0x2C,
    "minus": 0xBD,
    "-": 0xBD,
    "equal": 0xBB,
    "=": 0xBB,
    "[": 0xDB,
    "]": 0xDD,
    ";": 0xBA,
    "'": 0xDE,
    ",": 0xBC,
    ".": 0xBE,
    "/": 0xBF,
    "`": 0xC0,
}


def parse_hotkey_spec(seq: str) -> Optional[Tuple[int, int]]:
    """Parse a Qt key sequence string (e.g. 'Ctrl+F10', 'Ctrl+Shift+M') into (win_mods, vk_code).

    Returns None if the string is empty or unrecognized.
    """
    raw = (seq or "").strip()
    if not raw:
        return None
    tokens = [t.strip().lower().replace(" ", "") for t in raw.split("+") if t.strip()]
    if not tokens:
        return None

    mods = MOD_NOREPEAT
    vk: Optional[int] = None
    for tok in tokens:
        if tok in ("ctrl", "control"):
            mods |= MOD_CONTROL
        elif tok == "shift":
            mods |= MOD_SHIFT
        elif tok in ("alt", "option"):
            mods |= MOD_ALT
        elif tok in ("meta", "win", "super", "cmd"):
            mods |= MOD_WIN
        else:
            if tok in _VK_MAP:
                vk = _VK_MAP[tok]
            elif len(tok) == 1 and "a" <= tok <= "z":
                vk = ord(tok.upper())
            elif len(tok) == 1 and "0" <= tok <= "9":
                vk = ord(tok)
            else:
                return None

    if vk is None:
        return None
    return mods, vk


class GlobalHotkeyManager:
    """Thread-safe OS-level Global Hotkey manager (Windows RegisterHotKey; safe no-op on other OSes)."""

    def __init__(self, on_trigger: Callable[[str], None]):
        self._on_trigger = on_trigger
        self._lock = threading.Lock()
        self._bindings: Dict[str, str] = {}  # action_id -> key_sequence
        self._thread: Optional[threading.Thread] = None
        self._win_tid: int = 0
        self._stop_event = threading.Event()
        self._registered_count: int = 0

    @property
    def is_supported(self) -> bool:
        return os.name == "nt"

    @property
    def registered_count(self) -> int:
        return self._registered_count

    def set_bindings(self, bindings: Dict[str, str]) -> int:
        """Replace all registered global hotkeys and return how many valid specs were parsed."""
        cleaned: Dict[str, str] = {}
        valid = 0
        for action_id, seq in bindings.items():
            if seq and parse_hotkey_spec(seq) is not None:
                cleaned[action_id] = seq.strip()
                valid += 1

        with self._lock:
            self._bindings = cleaned

        if os.name == "nt":
            self._restart_win_thread()
        else:
            self._registered_count = valid
        return valid

    def _restart_win_thread(self) -> None:
        self.stop()
        with self._lock:
            if not self._bindings:
                return
            snapshot = dict(self._bindings)
        self._stop_event.clear()
        ready = threading.Event()
        self._thread = threading.Thread(
            target=self._win_loop,
            args=(snapshot, ready),
            name="studio-one-global-hotkeys",
            daemon=True,
        )
        self._thread.start()
        ready.wait(timeout=1.0)

    def _win_loop(self, snapshot: Dict[str, str], ready: threading.Event) -> None:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._win_tid = int(kernel32.GetCurrentThreadId())

        # Ensure message queue exists on this thread before RegisterHotKey
        msg = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)

        id_to_action: Dict[int, str] = {}
        next_id = 1
        for action_id, seq in snapshot.items():
            parsed = parse_hotkey_spec(seq)
            if parsed is None:
                continue
            mods, vk = parsed
            if user32.RegisterHotKey(None, next_id, mods, vk):
                id_to_action[next_id] = action_id
                next_id += 1

        self._registered_count = len(id_to_action)
        ready.set()

        try:
            while not self._stop_event.is_set():
                ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if ret <= 0:
                    break
                if msg.message == WM_HOTKEY:
                    hk_id = int(msg.wParam)
                    action = id_to_action.get(hk_id)
                    if action:
                        try:
                            self._on_trigger(action)
                        except Exception:
                            pass
        finally:
            for hk_id in id_to_action:
                try:
                    user32.UnregisterHotKey(None, hk_id)
                except Exception:
                    pass
            self._win_tid = 0

    def stop(self) -> None:
        self._stop_event.set()
        if os.name == "nt" and self._win_tid:
            try:
                import ctypes

                ctypes.windll.user32.PostThreadMessageW(self._win_tid, WM_QUIT, 0, 0)
            except Exception:
                pass
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=1.2)
        self._registered_count = 0
