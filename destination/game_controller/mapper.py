"""Map continuous ControlStateMessage values to variable-duration / discrete game keys."""

from __future__ import annotations

import math
from dataclasses import dataclass

from destination.game_controller.keyboard_backend import KeyBackend
from shared.config import DEFAULT_KEY_BINDINGS
from shared.messages import ControlStateMessage


@dataclass(frozen=True)
class MapperConfig:
    steer_deadzone: float = 0.02
    long_deadzone: float = 0.18
    steer_gamma: float = 1.00
    steer_full_lock: float = 0.92
    steer_cycle_s: float = 0.10  # 100 ms cycle: 20 ms micro-tap -> 55 ms medium hold -> 100% solid hold
    steer_min_press_s: float = 0.020  # >= 20 ms minimum press so 60 FPS games never drop micro-taps
    steer_min_duty: float = 0.15
    steer_max_duty: float = 1.00
    proportional_steering: bool = True


class GameControlMapper:
    """Translates ControlStateMessage into simultaneous key-down/key-up states.

    Uses instant-start, instant-cancel variable press duration per cycle:
    - Crossing out of neutral starts the key press on the very first tick (0 ms wait).
    - Press duration scales smoothly with steering angle (20 ms tap -> 60 ms hold -> solid hold).
    - Returning to neutral or reversing direction cancels the active press immediately.
    - Nitro and Drift are edge-triggered so sustained True flags cannot spam keys.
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
        self._prev_drift = False
        self._prev_steer_sign = 0
        self._cycle_start_t: float | None = None

    def _steering_duty(self, steering: float) -> float:
        if abs(steering) <= self.config.steer_deadzone:
            return 0.0
        span = max(1e-4, self.config.steer_full_lock - self.config.steer_deadzone)
        norm = min(1.0, (abs(steering) - self.config.steer_deadzone) / span)
        curved = norm ** self.config.steer_gamma
        duty = self.config.steer_min_duty + (self.config.steer_max_duty - self.config.steer_min_duty) * curved
        return duty if steering > 0.0 else -duty

    def _reset_steering_state(self) -> None:
        self._prev_steer_sign = 0
        self._cycle_start_t = None

    def _steering_key(self, steering: float, now: float) -> str | None:
        signed_duty = self._steering_duty(steering)
        if signed_duty == 0.0:
            self._reset_steering_state()
            return None

        sign = 1 if signed_duty > 0.0 else -1
        key = self.bindings["steer_right"] if sign > 0 else self.bindings["steer_left"]
        duty = abs(signed_duty)

        if not self.config.proportional_steering or duty >= 0.96:
            self._prev_steer_sign = sign
            self._cycle_start_t = now
            return key

        if sign != self._prev_steer_sign or self._cycle_start_t is None or now < self._cycle_start_t:
            self._prev_steer_sign = sign
            self._cycle_start_t = now

        cycle = max(1e-3, self.config.steer_cycle_s)
        elapsed = now - self._cycle_start_t
        if elapsed >= cycle:
            self._cycle_start_t += math.floor(elapsed / cycle) * cycle
            elapsed = now - self._cycle_start_t

        on_time = min(cycle, max(self.config.steer_min_press_s, duty * cycle))
        return key if elapsed < (on_time - 1e-6) else None

    def _longitudinal_key(self, longitudinal: float) -> str | None:
        if abs(longitudinal) <= self.config.long_deadzone:
            return None
        return self.bindings["brake"] if longitudinal < 0.0 else self.bindings["accelerate"]

    def apply(self, state: ControlStateMessage | None, is_stale: bool, now: float) -> set[str]:
        """Compute desired keys and update backend; releases all keys if inactive or stale."""
        if is_stale or state is None or not state.controller_active:
            self.backend.release_all()
            self._prev_nitro = False
            self._prev_drift = False
            self._reset_steering_state()
            return set()

        desired: set[str] = set()
        steer_key = self._steering_key(state.steering, now)
        if steer_key is not None:
            desired.add(steer_key)

        long_key = self._longitudinal_key(state.longitudinal)
        if long_key is not None:
            desired.add(long_key)

        # Momentary edge-triggered Nitro & Drift (prevents sustained gesture from spamming)
        if state.nitro and not self._prev_nitro:
            desired.add(self.bindings["nitro"])
        self._prev_nitro = state.nitro

        # Drift remains deliberately disabled until the target game binding is verified.
        drift_key = self.bindings.get("drift")
        if drift_key and state.drift and not self._prev_drift:
            desired.add(drift_key)
        self._prev_drift = state.drift

        self.backend.set_held(desired)
        return desired

    def release_all(self) -> None:
        self.backend.release_all()
        self._prev_nitro = False
        self._prev_drift = False
        self._reset_steering_state()
