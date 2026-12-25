"""Game control mapper reusing EdgeRacer's GameControlMapper + non-blocking SPIN macro."""

from __future__ import annotations

from destination.game_controller.keyboard_backend import (
    KeyBackend,
    MockKeyBackend,
    WindowsSendInputBackend,
)
from destination.game_controller.mapper import GameControlMapper, MapperConfig
from shared.messages import ControlStateMessage
from vision_wheel.engine.gesture_state import WheelControlState

WASD_KEY_BINDINGS: dict[str, str] = {
    "steer_left": "A",
    "steer_right": "D",
    "accelerate": "W",
    "brake": "S",
    "nitro": "SPACE",
    "drift": "",
}

ARROW_KEY_BINDINGS: dict[str, str] = {
    "steer_left": "LEFT",
    "steer_right": "RIGHT",
    "accelerate": "UP",
    "brake": "DOWN",
    "nitro": "SPACE",
    "drift": "",
}


def create_keyboard_backend(dry_run: bool = False) -> KeyBackend:
    """Create either MockKeyBackend (dry-run) or WindowsSendInputBackend."""
    if dry_run:
        return MockKeyBackend()
    return WindowsSendInputBackend()


DEFAULT_WHEEL_MAPPER_CONFIG = MapperConfig(
    steer_deadzone=0.02,
    long_deadzone=0.18,
    steer_gamma=1.80,       # gentle curve: small tilts = soft micro-taps, big tilts = fast turn
    steer_full_lock=0.96,   # hold solid key only near deliberate full lock
    steer_cycle_s=0.14,     # 140 ms cycle lets car settle smoothly between taps
    steer_min_press_s=0.020,  # >= 20 ms so 60 FPS games never drop a micro-tap
    steer_min_duty=0.14,    # ~20 ms tap / 120 ms coast for gentle lane changes
    steer_max_duty=0.85,    # caps harshness unless pushed to full lock
    proportional_steering=True,
)


class VisionWheelGameMapper:
    """Maps WheelControlState to live keyboard events with non-blocking macros.

    Reuses ``destination.game_controller.mapper.GameControlMapper`` read-only for
    instant-start, instant-cancel 100 Hz variable press duration steering, plus:
    - Non-blocking double-tap Brake/Drift (``S`` or ``DOWN``) on ``CROSS_SPIN``
    - Non-blocking short Nitro tap pulse (``SPACE``) on ``NITRO``
    - Guaranteed immediate release of all keys on deactivate or ``release_all()``
    """

    def __init__(
        self,
        backend: KeyBackend,
        arrows: bool = False,
        config: MapperConfig | None = None,
        spin_tap_s: float = 0.06,
        spin_gap_s: float = 0.08,
        nitro_pulse_s: float = 0.08,
    ) -> None:
        self.backend = backend
        self.bindings = dict(ARROW_KEY_BINDINGS if arrows else WASD_KEY_BINDINGS)
        self.base_mapper = GameControlMapper(
            backend=backend,
            bindings=self.bindings,
            config=config or DEFAULT_WHEEL_MAPPER_CONFIG,
        )
        self.spin_tap_s = max(0.02, spin_tap_s)
        self.spin_gap_s = max(0.02, spin_gap_s)
        self.nitro_pulse_s = max(0.02, nitro_pulse_s)

        self._seq: int = 0
        self._spin_start_ts: float | None = None
        self._nitro_until_ts: float = -1e9

    def _spin_macro_key(self, now: float) -> tuple[str | None, bool]:
        """Return ``(brake_key_or_none, macro_active)`` for the double-tap SPIN macro."""
        if self._spin_start_ts is None:
            return None, False
        elapsed = now - self._spin_start_ts
        t1 = self.spin_tap_s
        t2 = t1 + self.spin_gap_s
        t3 = t2 + self.spin_tap_s
        if elapsed < 0.0:
            return None, True
        if elapsed < t1:
            return self.bindings["brake"], True
        if elapsed < t2:
            return None, True
        if elapsed < t3:
            return self.bindings["brake"], True
        self._spin_start_ts = None
        return None, False

    def apply(self, state: WheelControlState | None, now: float) -> set[str]:
        """Compute desired held keys for ``now`` and send them to ``backend``."""
        if state is None or not state.controller_active:
            self._spin_start_ts = None
            self._nitro_until_ts = -1e9
            self.base_mapper.release_all()
            return set()

        # Trigger non-blocking double-tap SPIN macro
        if state.spin:
            self._spin_start_ts = now

        # Trigger non-blocking NITRO tap pulse
        if state.nitro:
            self._nitro_until_ts = now + self.nitro_pulse_s

        longitudinal = 0.0
        if state.brake:
            longitudinal = -1.0
        elif state.accel:
            longitudinal = 1.0

        self._seq += 1
        msg = ControlStateMessage(
            sequence=self._seq,
            timestamp=now,
            controller_active=True,
            steering=max(-1.0, min(1.0, state.steering)),
            longitudinal=longitudinal,
            nitro=False,  # handled via non-blocking pulse below
            drift=False,
            reason=state.reason or "ok",
        )

        # Compute base steering + pedal keys using GameControlMapper's exact logic
        desired: set[str] = set()
        steer_key = self.base_mapper._steering_key(msg.steering, now)
        if steer_key is not None:
            desired.add(steer_key)

        long_key = self.base_mapper._longitudinal_key(msg.longitudinal)
        if long_key is not None:
            desired.add(long_key)

        # Overlay non-blocking double-tap Brake macro for CROSS_SPIN
        spin_key, spin_active = self._spin_macro_key(now)
        if spin_active:
            desired.discard(self.bindings["brake"])
            if spin_key is not None:
                desired.add(spin_key)

        # Overlay non-blocking Nitro pulse
        if now < self._nitro_until_ts:
            desired.add(self.bindings["nitro"])

        self.backend.set_held(desired)
        return desired

    def release_all(self) -> None:
        self._spin_start_ts = None
        self._nitro_until_ts = -1e9
        self.base_mapper.release_all()
