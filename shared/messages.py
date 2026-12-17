"""Shared message schemas and validation for EdgeRacer."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

from shared.config import VALID_GESTURES


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _require_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class MotionSample:
    """Single synchronized 6-axis IMU sample."""

    t: float
    gyro_x: float
    gyro_y: float
    gyro_z: float
    accel_x: float
    accel_y: float
    accel_z: float

    def __post_init__(self) -> None:
        _require_finite_float(self.t, "t")
        for field_name in ("gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z"):
            _require_finite_float(getattr(self, field_name), field_name)

    def as_vector(self) -> tuple[float, float, float, float, float, float]:
        return (
            self.gyro_x,
            self.gyro_y,
            self.gyro_z,
            self.accel_x,
            self.accel_y,
            self.accel_z,
        )


@dataclass(frozen=True)
class MotionBatchMessage:
    """Batch of IMU samples sent from iot_device to edge_node."""

    device_id: str
    sequence: int
    timestamp: float
    samples: tuple[MotionSample, ...]

    def __post_init__(self) -> None:
        _require_non_empty_str(self.device_id, "device_id")
        _require_non_negative_int(self.sequence, "sequence")
        _require_finite_float(self.timestamp, "timestamp")
        if not self.samples:
            raise ValueError("samples must contain at least one MotionSample")

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "motion_batch",
            "device_id": self.device_id,
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "samples": [asdict(s) for s in self.samples],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MotionBatchMessage:
        if not isinstance(data, dict):
            raise ValueError("MotionBatchMessage payload must be a JSON object")
        if data.get("type") not in (None, "motion_batch"):
            raise ValueError(f"Unexpected message type: {data.get('type')!r}")
        raw_samples = data.get("samples")
        if not isinstance(raw_samples, list) or not raw_samples:
            raise ValueError("samples must be a non-empty list")
        samples = tuple(
            MotionSample(
                t=_require_finite_float(item.get("t"), "samples[].t"),
                gyro_x=_require_finite_float(item.get("gyro_x"), "samples[].gyro_x"),
                gyro_y=_require_finite_float(item.get("gyro_y"), "samples[].gyro_y"),
                gyro_z=_require_finite_float(item.get("gyro_z"), "samples[].gyro_z"),
                accel_x=_require_finite_float(item.get("accel_x"), "samples[].accel_x"),
                accel_y=_require_finite_float(item.get("accel_y"), "samples[].accel_y"),
                accel_z=_require_finite_float(item.get("accel_z"), "samples[].accel_z"),
            )
            if isinstance(item, dict)
            else (_ for _ in ()).throw(ValueError("each sample must be an object"))
            for item in raw_samples
        )
        return cls(
            device_id=_require_non_empty_str(data.get("device_id"), "device_id"),
            sequence=_require_non_negative_int(data.get("sequence"), "sequence"),
            timestamp=_require_finite_float(data.get("timestamp"), "timestamp"),
            samples=samples,
        )

    @classmethod
    def from_json(cls, raw: str | bytes) -> MotionBatchMessage:
        try:
            data = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON: {exc}") from exc
        return cls.from_dict(data)


@dataclass(frozen=True)
class VisionEventMessage:
    """Gesture event sent from camera_device to edge_node."""

    device_id: str
    sequence: int
    timestamp: float
    gesture: str
    confidence: float
    player_present: bool = True

    def __post_init__(self) -> None:
        _require_non_empty_str(self.device_id, "device_id")
        _require_non_negative_int(self.sequence, "sequence")
        _require_finite_float(self.timestamp, "timestamp")
        if self.gesture not in VALID_GESTURES:
            raise ValueError(f"gesture must be one of {VALID_GESTURES}, got {self.gesture!r}")
        conf = _require_finite_float(self.confidence, "confidence")
        if not 0.0 <= conf <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {conf}")
        _require_bool(self.player_present, "player_present")

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "vision_event",
            "device_id": self.device_id,
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "gesture": self.gesture,
            "confidence": self.confidence,
            "player_present": self.player_present,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VisionEventMessage:
        if not isinstance(data, dict):
            raise ValueError("VisionEventMessage payload must be a JSON object")
        if data.get("type") not in (None, "vision_event"):
            raise ValueError(f"Unexpected message type: {data.get('type')!r}")
        return cls(
            device_id=_require_non_empty_str(data.get("device_id"), "device_id"),
            sequence=_require_non_negative_int(data.get("sequence"), "sequence"),
            timestamp=_require_finite_float(data.get("timestamp"), "timestamp"),
            gesture=_require_non_empty_str(data.get("gesture"), "gesture"),
            confidence=_require_finite_float(data.get("confidence"), "confidence"),
            player_present=_require_bool(data.get("player_present", True), "player_present"),
        )

    @classmethod
    def from_json(cls, raw: str | bytes) -> VisionEventMessage:
        try:
            data = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON: {exc}") from exc
        return cls.from_dict(data)


@dataclass(frozen=True)
class ControlStateMessage:
    """Unified control state sent from edge_node to destination."""

    sequence: int
    timestamp: float
    controller_active: bool
    steering: float
    longitudinal: float
    nitro: bool = False
    drift: bool = False
    reason: str = "ok"

    def __post_init__(self) -> None:
        _require_non_negative_int(self.sequence, "sequence")
        _require_finite_float(self.timestamp, "timestamp")
        _require_bool(self.controller_active, "controller_active")
        steering = _require_finite_float(self.steering, "steering")
        longitudinal = _require_finite_float(self.longitudinal, "longitudinal")
        if not -1.0 <= steering <= 1.0:
            raise ValueError(f"steering must be in [-1, 1], got {steering}")
        if not -1.0 <= longitudinal <= 1.0:
            raise ValueError(f"longitudinal must be in [-1, 1], got {longitudinal}")
        _require_bool(self.nitro, "nitro")
        _require_bool(self.drift, "drift")
        _require_non_empty_str(self.reason, "reason")

    @classmethod
    def neutral(cls, sequence: int, timestamp: float, reason: str = "neutral") -> ControlStateMessage:
        return cls(
            sequence=sequence,
            timestamp=timestamp,
            controller_active=False,
            steering=0.0,
            longitudinal=0.0,
            nitro=False,
            drift=False,
            reason=reason,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "control_state",
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "controller_active": self.controller_active,
            "steering": round(self.steering, 5),
            "longitudinal": round(self.longitudinal, 5),
            "nitro": self.nitro,
            "drift": self.drift,
            "reason": self.reason,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ControlStateMessage:
        if not isinstance(data, dict):
            raise ValueError("ControlStateMessage payload must be a JSON object")
        if data.get("type") not in (None, "control_state"):
            raise ValueError(f"Unexpected message type: {data.get('type')!r}")
        return cls(
            sequence=_require_non_negative_int(data.get("sequence"), "sequence"),
            timestamp=_require_finite_float(data.get("timestamp"), "timestamp"),
            controller_active=_require_bool(data.get("controller_active"), "controller_active"),
            steering=_require_finite_float(data.get("steering"), "steering"),
            longitudinal=_require_finite_float(data.get("longitudinal"), "longitudinal"),
            nitro=_require_bool(data.get("nitro", False), "nitro"),
            drift=_require_bool(data.get("drift", False), "drift"),
            reason=_require_non_empty_str(data.get("reason", "ok"), "reason"),
        )

    @classmethod
    def from_json(cls, raw: str | bytes) -> ControlStateMessage:
        try:
            data = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON: {exc}") from exc
        return cls.from_dict(data)
