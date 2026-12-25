"""Keyboard output mapping and live HUD dashboard for vision_wheel."""

from vision_wheel.output.dashboard import render_dashboard
from vision_wheel.output.game_mapper import (
    ARROW_KEY_BINDINGS,
    WASD_KEY_BINDINGS,
    VisionWheelGameMapper,
    create_keyboard_backend,
)

__all__ = [
    "ARROW_KEY_BINDINGS",
    "WASD_KEY_BINDINGS",
    "VisionWheelGameMapper",
    "create_keyboard_backend",
    "render_dashboard",
]
