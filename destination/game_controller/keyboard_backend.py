"""Keyboard injection backends (Windows SendInput + Mock backend for testing)."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import sys
from abc import ABC, abstractmethod

VK_CODES: dict[str, int] = {
    "W": 0x57,
    "A": 0x41,
    "S": 0x53,
    "D": 0x44,
    "SPACE": 0x20,
    "SHIFT": 0x10,
    "LEFT": 0x25,
    "UP": 0x26,
    "RIGHT": 0x27,
    "DOWN": 0x28,
}


class KeyBackend(ABC):
    """Abstract keyboard state backend managing key-down and key-up transitions."""

    @abstractmethod
    def set_held(self, keys: set[str]) -> None:
        """Ensure exactly ``keys`` are currently held down."""

    @abstractmethod
    def release_all(self) -> None:
        """Release every currently held key."""


class MockKeyBackend(KeyBackend):
    """In-memory keyboard backend for deterministic unit and integration tests."""

    def __init__(self) -> None:
        self.held: set[str] = set()
        self.history: list[tuple[str, str]] = []  # ("down"|"up", key)

    def set_held(self, keys: set[str]) -> None:
        for key in sorted(self.held - keys):
            self.held.remove(key)
            self.history.append(("up", key))
        for key in sorted(keys - self.held):
            self.held.add(key)
            self.history.append(("down", key))

    def release_all(self) -> None:
        for key in sorted(tuple(self.held)):
            self.held.discard(key)
            self.history.append(("up", key))


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.wintypes.WORD),
        ("wScan", ctypes.wintypes.WORD),
        ("dwFlags", ctypes.wintypes.DWORD),
        ("time", ctypes.wintypes.DWORD),
        ("dwExtraInfo", ctypes.wintypes.WPARAM),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.wintypes.LONG),
        ("dy", ctypes.wintypes.LONG),
        ("mouseData", ctypes.wintypes.DWORD),
        ("dwFlags", ctypes.wintypes.DWORD),
        ("time", ctypes.wintypes.DWORD),
        ("dwExtraInfo", ctypes.wintypes.WPARAM),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", ctypes.wintypes.DWORD), ("u", _INPUT_UNION)]


class WindowsSendInputBackend(KeyBackend):
    """Windows user32 SendInput backend with scan codes and guaranteed key release."""

    KEYEVENTF_EXTENDEDKEY = 0x0001
    KEYEVENTF_KEYUP = 0x0002
    KEYEVENTF_SCANCODE = 0x0008
    INPUT_KEYBOARD = 1
    EXTENDED_KEYS = {"LEFT", "UP", "RIGHT", "DOWN"}

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise OSError("WindowsSendInputBackend is supported on Windows only.")
        self._user32 = ctypes.windll.user32
        self._user32.SendInput.argtypes = (
            ctypes.wintypes.UINT,
            ctypes.POINTER(_INPUT),
            ctypes.c_int,
        )
        self._user32.SendInput.restype = ctypes.wintypes.UINT
        self.held: set[str] = set()

    def _send_key(self, key: str, key_up: bool) -> None:
        upper = key.upper()
        vk = VK_CODES[upper]
        scan = self._user32.MapVirtualKeyW(vk, 0)
        flags = self.KEYEVENTF_SCANCODE | (self.KEYEVENTF_KEYUP if key_up else 0)
        if upper in self.EXTENDED_KEYS:
            flags |= self.KEYEVENTF_EXTENDEDKEY
        event = _INPUT(type=self.INPUT_KEYBOARD, ki=_KEYBDINPUT(vk, scan, flags, 0, 0))
        sent = self._user32.SendInput(1, ctypes.pointer(event), ctypes.sizeof(_INPUT))
        if sent != 1:
            raise ctypes.WinError()

    def set_held(self, keys: set[str]) -> None:
        for key in sorted(self.held - keys):
            self._send_key(key, key_up=True)
            self.held.remove(key)
        for key in sorted(keys - self.held):
            self._send_key(key, key_up=False)
            self.held.add(key)

    def release_all(self) -> None:
        for key in sorted(tuple(self.held)):
            try:
                self._send_key(key, key_up=True)
            finally:
                self.held.discard(key)
