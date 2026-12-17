"""Map continuous ControlStateMessage values to high-frequency Sigma-Delta / discrete game keys."""

from __future__ import annotations

from dataclasses import dataclass

from destination.game_controller.keyboard_backend import KeyBackend
from shared.config import DEFAULT_KEY_BINDINGS
from shared.messages import ControlStateMessage


@dataclass(frozen=True)
class MapperConfig:
    steer_deadzone: float = 0.02
    long_deadzone: float = 0.18
    steer_gamma: float = 0.90
    steer_full_lock: float = 0.90
    steer_min_duty: float = 0.10
    steer_max_duty: float = 1.00
    steer_min_pulse_ticks: int = 2  # >= 20 ms at 100 Hz so 60 FPS games never drop micro-taps
    proportional_steering: bool = True


class GameControlMapper:
    """Translates ControlStateMessage into simultaneous key-down/key-up states.

    Uses a 100 Hz Sigma-Delta accumulator with a minimum 20 ms pulse quantum so
    micro-adjustments register reliably in 60 FPS games without slow PWM stutter,
    and resets immediately on zero-crossing or direction reversal.
    """

    def __init__(
        self,
        backend: KeyBackend,
        bindings: dict[str, str] | None = None,
        config: MapperConfig | None = None,
    ) -> None:
        self.backend = backend
        self.bindings = dict(bindings or DEFAULT_KEY_BINDINGS)
        self.config = config or MapperConfig()
        self._prev_nitro = False
        self._steer_acc = 0.0
        self._prev_steer_sign = 0
        self._hold_ticks = 0
        self._hold_sign = 0

    def _steering_duty(self, steering: float) -> float:
        if abs(steering) <= self.config.steer_deadzone:
            return 0.0
        span = max(1e-4, self.config.steer_full_lock - self.config.steer_deadzone)
        norm = min(1.0, (abs(steering) - self.config.steer_deadzone) / span)
        curved = norm ** self.config.steer_gamma
        duty = self.config.steer_min_duty + (self.config.steer_max_duty - self.config.steer_min_duty) * curved
        return duty if steering > 0.0 else -duty

    def _reset_steering_state(self) -> None:
        self._steer_acc = 0.0
        self._prev_steer_sign = 0
        self._hold_ticks = 0
        self._hold_sign = 0

    def _steering_key(self, steering: float, _now: float) -> str | None:
        signed_duty = self._steering_duty(steering)
        if signed_duty == 0.0:
            self._reset_steering_state()
            return None

        sign = 1 if signed_duty > 0.0 else -1
        key = self.bindings["steer_right"] if sign > 0 else self.bindings["steer_left"]
        if not self.config.proportional_steering or abs(signed_duty) >= 0.98:
            self._steer_acc = 0.0
            self._prev_steer_sign = sign
            self._hold_ticks = 0
            self._hold_sign = sign
            return key

        # Reset accumulator and active pulse immediately on direction reversal
        if sign != self._prev_steer_sign:
            self._steer_acc = 0.0
            self._prev_steer_sign = sign
            self._hold_ticks = 0
            self._hold_sign = 0

        self._steer_acc += signed_duty
        if self._hold_ticks > 0 and self._hold_sign == sign:
            self._hold_ticks -= 1
            return key

        pulse_ticks = max(1, self.config.steer_min_pulse_ticks)
        if abs(self._steer_acc) >= 1.0:
            self._steer_acc -= sign * float(pulse_ticks)
            self._hold_ticks = pulse_ticks - 1
            self._hold_sign = sign
            return key
        return None

    def _longitudinal_key(self, longitudinal: float) -> str | None:
        if abs(longitudinal) <= self.config.long_deadzone:
            return None
        return self.bindings["brake"] if longitudinal < 0.0 else self.bindings["accelerate"]

    def apply(self, state: ControlStateMessage | None, is_stale: bool, now: float) -> set[str]:
        """Compute desired keys and update backend; releases all keys if inactive or stale."""
        if is_stale or state is None or not state.controller_active:
            self.backend.release_all()
            self._prev_nitro = False
            self._reset_steering_state()
            return set()

        desired: set[str] = set()
        steer_key = self._steering_key(state.steering, now)
        if steer_key is not None:
            desired.add(steer_key)

        long_key = self._longitudinal_key(state.longitudinal)
        if long_key is not None:
            desired.add(long_key)

        # Momentary edge-triggered Nitro (prevents sustained gesture from spamming)
        if state.nitro and not self._prev_nitro:
            desired.add(self.bindings["nitro"])
        self._prev_nitro = state.nitro

        if state.drift:
            desired.add(self.bindings["drift"])

        self.backend.set_held(desired)
        return desired

    def release_all(self) -> None:
        self.backend.release_all()
        self._prev_nitro = False
        self._reset_steering_state()
