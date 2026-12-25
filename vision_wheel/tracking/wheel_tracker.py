"""Spatial two-fist steering wheel tracker with dropout hold and gentle decay."""

from __future__ import annotations

import math
from dataclasses import dataclass

from vision_wheel.messages import HandObservation, TwoHandFrameMessage


def _wrap_angle_rad(angle: float) -> float:
    """Wrap angle in radians into (-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _dist2(a: tuple[float, float], b: tuple[float, float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return dx * dx + dy * dy


@dataclass(frozen=True)
class WheelState:
    """Output of a single wheel-tracker update step."""

    timestamp: float
    num_hands: int
    left_hand: HandObservation | None
    right_hand: HandObservation | None
    raw_angle_rad: float | None
    angle_rad: float
    normalized_steering: float
    wrist_dx: float | None
    status: str  # "tracking", "hold", "decay", or "idle"
    dropout_s: float
    continuity_swapped: bool = False


class WheelTracker:
    """Tracks left/right wheel hands spatially and converts tilt into steering in [-1, 1].

    MediaPipe's Left/Right handedness strings frequently flip on closed fists, so
    hand identity is maintained by spatial X order and frame-to-frame wrist continuity.

    Image-coordinate sign convention (y increases downward):
    - Steering LEFT  (counter-clockwise): left wrist lowers (y_L > y_R) -> angle < 0 -> steering < 0
    - Steering RIGHT (clockwise):         right wrist lowers (y_R > y_L) -> angle > 0 -> steering > 0
    """

    def __init__(
        self,
        max_steer_deg: float = 32.0,
        hold_duration_s: float = 0.40,
        decay_tau_s: float = 0.35,
        min_wrist_dx: float = 0.08,
        angle_clamp_rad: float = math.radians(75.0),
    ) -> None:
        if max_steer_deg <= 0.0:
            raise ValueError(f"max_steer_deg must be > 0, got {max_steer_deg}")
        if hold_duration_s < 0.0:
            raise ValueError(f"hold_duration_s must be >= 0, got {hold_duration_s}")
        if decay_tau_s <= 0.0:
            raise ValueError(f"decay_tau_s must be > 0, got {decay_tau_s}")

        self.max_steer_rad = math.radians(max_steer_deg)
        self.hold_duration_s = hold_duration_s
        self.decay_tau_s = decay_tau_s
        self.min_wrist_dx = min_wrist_dx
        self.angle_clamp_rad = angle_clamp_rad

        self.neutral_angle_rad: float = 0.0
        self._last_left_xy: tuple[float, float] | None = None
        self._last_right_xy: tuple[float, float] | None = None
        self._last_angle_rad: float = 0.0
        self._last_valid_ts: float | None = None
        self._last_update_ts: float | None = None
        self._has_tracked: bool = False

    def calibrate_neutral(self, angle_rad: float | None = None) -> float:
        """Set neutral wheel angle to ``angle_rad`` (or current raw wheel angle)."""
        if angle_rad is None:
            self.neutral_angle_rad = self._last_angle_rad + self.neutral_angle_rad
        else:
            self.neutral_angle_rad = _wrap_angle_rad(float(angle_rad))
        return self.neutral_angle_rad

    def reset(self) -> None:
        """Clear tracking history and steering state."""
        self.neutral_angle_rad = 0.0
        self._last_left_xy = None
        self._last_right_xy = None
        self._last_angle_rad = 0.0
        self._last_valid_ts = None
        self._last_update_ts = None
        self._has_tracked = False

    def _pair_two_hands(
        self, h0: HandObservation, h1: HandObservation
    ) -> tuple[HandObservation, HandObservation, bool]:
        """Assign two hands to (left, right) using continuity when available, else X order."""
        p0, p1 = h0.wrist_xy, h1.wrist_xy
        # Default spatial X order
        if p0[0] <= p1[0]:
            left_x, right_x = h0, h1
        else:
            left_x, right_x = h1, h0

        if self._last_left_xy is None or self._last_right_xy is None:
            return left_x, right_x, False

        # Compare assignment cost: keep spatial X order vs. swap to preserve continuity
        keep_cost = _dist2(left_x.wrist_xy, self._last_left_xy) + _dist2(
            right_x.wrist_xy, self._last_right_xy
        )
        swap_cost = _dist2(right_x.wrist_xy, self._last_left_xy) + _dist2(
            left_x.wrist_xy, self._last_right_xy
        )
        # Only override X order if continuity strongly favors keeping previous identity
        # (handles momentary crossings without getting permanently inverted).
        if swap_cost + 1e-4 < keep_cost:
            return right_x, left_x, True
        return left_x, right_x, False

    def _assign_single_hand(self, h: HandObservation) -> tuple[HandObservation | None, HandObservation | None]:
        """Assign a single detected hand to the closest previous slot, else spatial side."""
        xy = h.wrist_xy
        if self._last_left_xy is not None and self._last_right_xy is not None:
            if _dist2(xy, self._last_left_xy) <= _dist2(xy, self._last_right_xy):
                return h, None
            return None, h
        if xy[0] < 0.5:
            return h, None
        return None, h

    def _angle_to_steering(self, angle_rad: float) -> float:
        clamped = max(-self.max_steer_rad, min(self.max_steer_rad, angle_rad))
        return clamped / self.max_steer_rad

    def _handle_dropout(self, ts: float, num_hands: int, left: HandObservation | None, right: HandObservation | None) -> WheelState:
        if not self._has_tracked or self._last_valid_ts is None:
            self._last_update_ts = ts
            return WheelState(
                timestamp=ts,
                num_hands=num_hands,
                left_hand=left,
                right_hand=right,
                raw_angle_rad=None,
                angle_rad=0.0,
                normalized_steering=0.0,
                wrist_dx=None,
                status="idle",
                dropout_s=0.0,
            )

        dropout_s = max(0.0, ts - self._last_valid_ts)
        dt = max(0.0, ts - (self._last_update_ts if self._last_update_ts is not None else ts))
        self._last_update_ts = ts

        if dropout_s <= self.hold_duration_s:
            status = "hold"
        else:
            status = "decay"
            # Exponential decay toward neutral (0 rad) after hold window
            decay_factor = math.exp(-dt / self.decay_tau_s) if dt > 0.0 else 1.0
            self._last_angle_rad *= decay_factor
            if abs(self._last_angle_rad) < 1e-4:
                self._last_angle_rad = 0.0

        return WheelState(
            timestamp=ts,
            num_hands=num_hands,
            left_hand=left,
            right_hand=right,
            raw_angle_rad=None,
            angle_rad=self._last_angle_rad,
            normalized_steering=self._angle_to_steering(self._last_angle_rad),
            wrist_dx=None,
            status=status,
            dropout_s=dropout_s,
        )

    def update(self, frame: TwoHandFrameMessage) -> WheelState:
        """Process one TwoHandFrameMessage and return the updated WheelState."""
        ts = frame.timestamp
        num_hands = frame.num_hands

        if num_hands == 0:
            return self._handle_dropout(ts, 0, None, None)

        if num_hands == 1:
            left, right = self._assign_single_hand(frame.hands[0])
            if left is not None:
                self._last_left_xy = left.wrist_xy
            if right is not None:
                self._last_right_xy = right.wrist_xy
            return self._handle_dropout(ts, 1, left, right)

        # Two hands detected
        left, right, swapped = self._pair_two_hands(frame.hands[0], frame.hands[1])
        lx, ly = left.wrist_xy
        rx, ry = right.wrist_xy
        self._last_left_xy = (lx, ly)
        self._last_right_xy = (rx, ry)

        dx = rx - lx
        dy = ry - ly
        wrist_dx = abs(dx)

        # Guard against degenerate overlapping/crossed wrists: hold smoothly instead of spiking
        if wrist_dx < self.min_wrist_dx:
            return self._handle_dropout(ts, 2, left, right)

        # Ensure angle uses left-to-right vector even if continuity briefly swapped
        raw_angle = math.atan2(dy, dx) if dx >= 0.0 else math.atan2(-dy, -dx)
        rel_angle = _wrap_angle_rad(raw_angle - self.neutral_angle_rad)
        rel_angle = max(-self.angle_clamp_rad, min(self.angle_clamp_rad, rel_angle))

        self._last_angle_rad = rel_angle
        self._last_valid_ts = ts
        self._last_update_ts = ts
        self._has_tracked = True

        return WheelState(
            timestamp=ts,
            num_hands=2,
            left_hand=left,
            right_hand=right,
            raw_angle_rad=raw_angle,
            angle_rad=rel_angle,
            normalized_steering=self._angle_to_steering(rel_angle),
            wrist_dx=wrist_dx,
            status="tracking",
            dropout_s=0.0,
            continuity_swapped=swapped,
        )
