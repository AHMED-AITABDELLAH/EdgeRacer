"""Crossed-fist detector (CROSS_SPIN) with hysteresis, debouncing, and uncross re-arming."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CrossSpinStatus:
    """Output of a single CrossSpinDetector update."""

    crossed: bool
    triggered: bool
    wrist_dx: float | None
    armed: bool


class CrossSpinDetector:
    """Detects crossed fists from normalized wrist separation ``dx``.

    Calibrated from recorded clips:
    - Normal two-fist wheel separation: dx ≈ 0.39 – 0.67
    - Crossed fists separation:         dx ≈ 0.04 – 0.17

    Emits ``triggered=True`` once per cross and re-arms only after wrists separate
    above ``uncross_dx_threshold`` for ``uncross_confirm_frames`` consecutive frames.
    """

    def __init__(
        self,
        cross_dx_threshold: float = 0.22,
        uncross_dx_threshold: float = 0.30,
        confirm_frames: int = 2,
        uncross_confirm_frames: int = 3,
        cooldown_s: float = 0.80,
    ) -> None:
        if not (0.0 < cross_dx_threshold < uncross_dx_threshold):
            raise ValueError(
                f"Expected 0 < cross_dx_threshold ({cross_dx_threshold}) < "
                f"uncross_dx_threshold ({uncross_dx_threshold})"
            )
        if confirm_frames < 1 or uncross_confirm_frames < 1:
            raise ValueError("confirm_frames and uncross_confirm_frames must be >= 1")
        if cooldown_s < 0.0:
            raise ValueError(f"cooldown_s must be >= 0, got {cooldown_s}")

        self.cross_dx_threshold = cross_dx_threshold
        self.uncross_dx_threshold = uncross_dx_threshold
        self.confirm_frames = confirm_frames
        self.uncross_confirm_frames = uncross_confirm_frames
        self.cooldown_s = cooldown_s

        self._armed: bool = True
        self._crossed: bool = False
        self._cross_streak: int = 0
        self._uncross_streak: int = 0
        self._last_trigger_ts: float = -1e9

    def reset(self) -> None:
        self._armed = True
        self._crossed = False
        self._cross_streak = 0
        self._uncross_streak = 0
        self._last_trigger_ts = -1e9

    def update(self, timestamp: float, wrist_dx: float | None, num_hands: int) -> CrossSpinStatus:
        """Update cross state from current frame wrist separation."""
        if num_hands < 2 or wrist_dx is None:
            # Brief dropouts do not re-arm or trigger a false spin
            self._cross_streak = 0
            self._uncross_streak = 0
            return CrossSpinStatus(
                crossed=self._crossed,
                triggered=False,
                wrist_dx=wrist_dx,
                armed=self._armed,
            )

        triggered = False
        if wrist_dx <= self.cross_dx_threshold:
            self._cross_streak += 1
            self._uncross_streak = 0
            if self._cross_streak >= self.confirm_frames:
                self._crossed = True
                if self._armed and (timestamp - self._last_trigger_ts) >= self.cooldown_s:
                    triggered = True
                    self._armed = False
                    self._last_trigger_ts = timestamp
        elif wrist_dx >= self.uncross_dx_threshold:
            self._cross_streak = 0
            self._uncross_streak += 1
            if self._uncross_streak >= self.uncross_confirm_frames:
                self._crossed = False
                self._armed = True
        else:
            # Inside hysteresis deadband: hold previous state
            self._cross_streak = 0
            self._uncross_streak = 0

        return CrossSpinStatus(
            crossed=self._crossed,
            triggered=triggered,
            wrist_dx=wrist_dx,
            armed=self._armed,
        )
