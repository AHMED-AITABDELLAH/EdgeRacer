"""Two-hand gesture state machine enforcing all 7 confirmed vision_wheel rules."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WheelControlState:
    """Unified control state emitted by TwoHandGestureStateMachine."""

    timestamp: float
    controller_active: bool
    steering: float
    accel: bool
    brake: bool
    nitro: bool
    spin: bool
    reason: str


class TwoHandGestureStateMachine:
    """Debounced state machine combining per-hand pose classes with two-hand rules.

    Confirmed rules:
    1. STEER:       continuous [-1, 1] while controller is ACTIVE.
    2. INDEX_ACCEL: BOTH hands INDEX_ACCEL (continuous hold; steering stays active).
    3. PINKY_BRAKE: BOTH hands PINKY_BRAKE (continuous hold; steering stays active; overrides accel).
    4. ACTIVATE:    INACTIVE + RIGHT hand ONLY THUMBS_UP (left absent or != THUMBS_UP).
    5. DEACTIVATE:  RIGHT hand THUMBS_DOWN (highest priority; immediately releases all actions).
    6. CROSS_SPIN:  both fists crossed -> emits spin=True once per cross (re-arms on uncross).
    7. NITRO:       ACTIVE + BOTH hands THUMBS_UP (edge-triggered once per gesture + cooldown).
    """

    def __init__(
        self,
        min_pose_confidence: float = 0.65,
        activate_frames: int = 5,
        deactivate_frames: int = 4,
        pedal_frames: int = 2,
        pedal_release_frames: int = 2,
        nitro_frames: int = 3,
        nitro_cooldown_s: float = 1.0,
    ) -> None:
        self.min_pose_confidence = min_pose_confidence
        self.activate_frames = max(1, activate_frames)
        self.deactivate_frames = max(1, deactivate_frames)
        self.pedal_frames = max(1, pedal_frames)
        self.pedal_release_frames = max(1, pedal_release_frames)
        self.nitro_frames = max(1, nitro_frames)
        self.nitro_cooldown_s = max(0.0, nitro_cooldown_s)

        self.active: bool = False
        self._activate_streak: int = 0
        self._deactivate_streak: int = 0
        self._accel_on_streak: int = 0
        self._accel_off_streak: int = 0
        self._brake_on_streak: int = 0
        self._brake_off_streak: int = 0
        self._accel_held: bool = False
        self._brake_held: bool = False
        self._nitro_streak: int = 0
        self._nitro_armed: bool = True
        self._last_nitro_ts: float = -1e9

    def reset(self) -> None:
        self.active = False
        self._activate_streak = 0
        self._deactivate_streak = 0
        self._accel_on_streak = 0
        self._accel_off_streak = 0
        self._brake_on_streak = 0
        self._brake_off_streak = 0
        self._accel_held = False
        self._brake_held = False
        self._nitro_streak = 0
        self._nitro_armed = True
        self._last_nitro_ts = -1e9

    def _effective_pose(self, label: str | None, confidence: float) -> str:
        if not label or confidence < self.min_pose_confidence:
            return "NONE"
        return label

    def update(
        self,
        timestamp: float,
        steering: float,
        left_pose: str | None,
        left_conf: float,
        right_pose: str | None,
        right_conf: float,
        cross_triggered: bool = False,
    ) -> WheelControlState:
        """Process one frame of pose classifications and spatial wheel/cross outputs."""
        lp = self._effective_pose(left_pose, left_conf)
        rp = self._effective_pose(right_pose, right_conf)

        # Priority 1: DEACTIVATE (RIGHT hand THUMBS_DOWN)
        if rp == "THUMBS_DOWN":
            self._deactivate_streak += 1
            if self._deactivate_streak >= self.deactivate_frames:
                self.active = False
                self._activate_streak = 0
                self._accel_held = False
                self._brake_held = False
                self._accel_on_streak = 0
                self._brake_on_streak = 0
                self._nitro_streak = 0
                self._nitro_armed = True
                return WheelControlState(
                    timestamp=timestamp,
                    controller_active=False,
                    steering=0.0,
                    accel=False,
                    brake=False,
                    nitro=False,
                    spin=False,
                    reason="deactivate_thumbs_down",
                )
        else:
            self._deactivate_streak = 0

        # Priority 2: ACTIVATE (INACTIVE + RIGHT hand ONLY THUMBS_UP)
        if not self.active:
            if rp == "THUMBS_UP" and lp != "THUMBS_UP":
                self._activate_streak += 1
                if self._activate_streak >= self.activate_frames:
                    self.active = True
                    self._activate_streak = 0
                    self._nitro_armed = False  # don't immediately fire nitro on the same hold
                    self._nitro_streak = 0
                    return WheelControlState(
                        timestamp=timestamp,
                        controller_active=True,
                        steering=float(steering),
                        accel=False,
                        brake=False,
                        nitro=False,
                        spin=False,
                        reason="activate_thumbs_up_right",
                    )
            else:
                self._activate_streak = 0

            return WheelControlState(
                timestamp=timestamp,
                controller_active=False,
                steering=0.0,
                accel=False,
                brake=False,
                nitro=False,
                spin=False,
                reason="inactive",
            )

        # ACTIVE state: simultaneous steering + pedals + edge-triggered nitro & cross spin
        both_accel = (lp == "INDEX_ACCEL") and (rp == "INDEX_ACCEL")
        both_brake = (lp == "PINKY_BRAKE") and (rp == "PINKY_BRAKE")
        both_thumbs_up = (lp == "THUMBS_UP") and (rp == "THUMBS_UP")

        # Brake hold with hysteresis
        if both_brake:
            self._brake_on_streak += 1
            self._brake_off_streak = 0
            if self._brake_on_streak >= self.pedal_frames:
                self._brake_held = True
        else:
            self._brake_on_streak = 0
            self._brake_off_streak += 1
            if self._brake_off_streak >= self.pedal_release_frames:
                self._brake_held = False

        # Accel hold with hysteresis
        if both_accel:
            self._accel_on_streak += 1
            self._accel_off_streak = 0
            if self._accel_on_streak >= self.pedal_frames:
                self._accel_held = True
        else:
            self._accel_on_streak = 0
            self._accel_off_streak += 1
            if self._accel_off_streak >= self.pedal_release_frames:
                self._accel_held = False

        # Brake overrides accel if both somehow trigger
        brake_out = self._brake_held
        accel_out = self._accel_held and not brake_out

        # NITRO: edge-triggered on BOTH hands THUMBS_UP + cooldown
        nitro_out = False
        if both_thumbs_up:
            self._nitro_streak += 1
            if (
                self._nitro_streak >= self.nitro_frames
                and self._nitro_armed
                and (timestamp - self._last_nitro_ts) >= self.nitro_cooldown_s
            ):
                nitro_out = True
                self._nitro_armed = False
                self._last_nitro_ts = timestamp
        else:
            self._nitro_streak = 0
            self._nitro_armed = True

        spin_out = bool(cross_triggered)

        reason = "active_steer"
        if spin_out:
            reason = "cross_spin"
        elif nitro_out:
            reason = "nitro"
        elif brake_out:
            reason = "pinky_brake"
        elif accel_out:
            reason = "index_accel"

        return WheelControlState(
            timestamp=timestamp,
            controller_active=True,
            steering=float(steering),
            accel=accel_out,
            brake=brake_out,
            nitro=nitro_out,
            spin=spin_out,
            reason=reason,
        )
