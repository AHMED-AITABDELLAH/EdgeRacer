"""Map continuous ControlStateMessage values to proportional/discrete game keys."""

from __future__ import annotations

from dataclasses import dataclass

from destination.game_controller.keyboard_backend import KeyBackend
from shared.config import DEFAULT_KEY_BINDINGS
from shared.messages import ControlStateMessage


@dataclass(frozen=True)
class MapperConfig:
    steer_deadzone: float = 0.10
    long_deadzone: float = 0.18
    steer_cycle_s: float = 0.12
    steer_min_duty: float = 0.25
    steer_max_duty: float = 1.00
    proportional_steering: bool = True


class GameControlMapper:
    """Translates ControlStateMessage into simultaneous key-down/key-up states."""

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

    def _steering_key(self, steering: float, now: float) -> str | None:
        if abs(steering) <= self.config.steer_deadzone:
            return None
        key = self.bindings["steer_left"] if steering < 0.0 else self.bindings["steer_right"]
        if not self.config.proportional_steering:
            return key

        strength = min(
            1.0,
            (abs(steering) - self.config.steer_deadzone) / (1.0 - self.config.steer_deadzone),
        )
        duty = self.config.steer_min_duty + (self.config.steer_max_duty - self.config.steer_min_duty) * strength
        if duty >= 0.98:
            return key
        phase = (now % self.config.steer_cycle_s) / self.config.steer_cycle_s
        return key if phase < duty else None

    def _longitudinal_key(self, longitudinal: float) -> str | None:
        if abs(longitudinal) <= self.config.long_deadzone:
            return None
        return self.bindings["brake"] if longitudinal < 0.0 else self.bindings["accelerate"]

    def apply(self, state: ControlStateMessage | None, is_stale: bool, now: float) -> set[str]:
        """Compute desired keys and update backend; releases all keys if inactive or stale."""
        if is_stale or state is None or not state.controller_active:
            self.backend.release_all()
            self._prev_nitro = False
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
