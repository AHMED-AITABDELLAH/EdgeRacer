"""Explicit controller state machine with calibration and emergency neutral safety."""

from __future__ import annotations

from enum import Enum

from shared.config import STALE_MOTION_TIMEOUT_S
from shared.messages import ControlStateMessage


class ControllerMode(str, Enum):
    CALIBRATING = "calibrating"
    INACTIVE = "inactive"
    ACTIVE = "active"
    EMERGENCY_NEUTRAL = "emergency_neutral"


class ControllerStateManager:
    """Manages activation, calibration, and stale-input neutralization."""

    def __init__(
        self,
        auto_activate: bool = True,
        stale_timeout_s: float = STALE_MOTION_TIMEOUT_S,
        require_vision: bool = False,
    ) -> None:
        self.require_vision = require_vision
        self.auto_activate = False if require_vision else auto_activate
        self.stale_timeout_s = stale_timeout_s
        self.mode = ControllerMode.CALIBRATING
        self._sequence = 0
        self._pending_vision_activation = False

    def on_calibration_complete(self) -> None:
        if self.auto_activate or self._pending_vision_activation:
            self.mode = ControllerMode.ACTIVE
        else:
            self.mode = ControllerMode.INACTIVE
        self._pending_vision_activation = False

    def on_gesture(self, gesture: str, confidence: float = 1.0, min_confidence: float = 0.7) -> None:
        if confidence < min_confidence:
            return
        if gesture == "POINTING_UP":
            self._pending_vision_activation = False
            self.mode = ControllerMode.INACTIVE
        elif gesture == "OPEN_PALM":
            if self.mode == ControllerMode.CALIBRATING:
                self._pending_vision_activation = True
            elif self.mode in (ControllerMode.INACTIVE, ControllerMode.EMERGENCY_NEUTRAL):
                self.mode = ControllerMode.ACTIVE

    def step(
        self,
        timestamp: float,
        motion_age_s: float,
        has_full_window: bool,
        is_calibrated: bool,
        steering: float = 0.0,
        longitudinal: float = 0.0,
        nitro: bool = False,
        drift: bool = False,
        vision_stale: bool = False,
    ) -> ControlStateMessage:
        self._sequence += 1

        if motion_age_s > self.stale_timeout_s:
            self._pending_vision_activation = False
            if self.mode == ControllerMode.ACTIVE:
                self.mode = ControllerMode.EMERGENCY_NEUTRAL
            return ControlStateMessage.neutral(self._sequence, timestamp, reason="stale_motion")

        if not is_calibrated:
            self.mode = ControllerMode.CALIBRATING
            return ControlStateMessage.neutral(self._sequence, timestamp, reason="calibrating")

        if not has_full_window:
            if self.require_vision and vision_stale:
                self._pending_vision_activation = False
                if self.mode == ControllerMode.ACTIVE:
                    self.mode = ControllerMode.EMERGENCY_NEUTRAL
            reason = "calibrating" if self.mode == ControllerMode.CALIBRATING else "buffering_motion"
            return ControlStateMessage.neutral(self._sequence, timestamp, reason=reason)

        if self.require_vision and vision_stale:
            self._pending_vision_activation = False
            if self.mode == ControllerMode.ACTIVE:
                self.mode = ControllerMode.EMERGENCY_NEUTRAL
            return ControlStateMessage.neutral(self._sequence, timestamp, reason="stale_vision")

        if self.mode == ControllerMode.CALIBRATING:
            self.on_calibration_complete()
        elif self.mode == ControllerMode.EMERGENCY_NEUTRAL and self.auto_activate:
            self.mode = ControllerMode.ACTIVE

        if self.mode != ControllerMode.ACTIVE:
            return ControlStateMessage.neutral(self._sequence, timestamp, reason=self.mode.value)

        return ControlStateMessage(
            sequence=self._sequence,
            timestamp=timestamp,
            controller_active=True,
            steering=max(-1.0, min(1.0, float(steering))),
            longitudinal=max(-1.0, min(1.0, float(longitudinal))),
            nitro=nitro,
            drift=drift,
            reason="ok",
        )
