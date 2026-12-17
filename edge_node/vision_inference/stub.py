"""Placeholder vision state interface for future Smartphone 2 gesture integration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VisionState:
    gesture: str = "NONE"
    confidence: float = 0.0
    player_present: bool = True
    timestamp: float = 0.0
