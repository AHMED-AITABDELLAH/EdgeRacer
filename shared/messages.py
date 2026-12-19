"""Shared message schemas and validation for EdgeRacer."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

from shared.config import (
    NUM_HAND_LANDMARKS,
    VALID_CAMERA_SOURCES,
    VALID_GESTURES,
    VALID_HANDEDNESS,
)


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
class HandLandmarkFrameMessage:
    """Timestamped, sequenced 21-point hand-landmark frame sent from camera_device to edge_node."""

    device_id: str
    sequence: int
    timestamp: float
    source: str
    hand_present: bool
    handedness: str = "Unknown"
    detector_confidence: float = 0.0
    landmarks: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty_str(self.device_id, "device_id")
        _require_non_negative_int(self.sequence, "sequence")
        _require_finite_float(self.timestamp, "timestamp")
        if self.source not in VALID_CAMERA_SOURCES:
            raise ValueError(f"source must be one of {VALID_CAMERA_SOURCES}, got {self.source!r}")
        _require_bool(self.hand_present, "hand_present")
        if self.handedness not in VALID_HANDEDNESS:
            raise ValueError(f"handedness must be one of {VALID_HANDEDNESS}, got {self.handedness!r}")
        conf = _require_finite_float(self.detector_confidence, "detector_confidence")
        if not 0.0 <= conf <= 1.0:
            raise ValueError(f"detector_confidence must be in [0, 1], got {conf}")

        if not self.hand_present:
            if len(self.landmarks) != 0:
                raise ValueError("landmarks must be empty when hand_present is False")
            return

        if len(self.landmarks) != NUM_HAND_LANDMARKS:
            raise ValueError(
                f"landmarks must contain {NUM_HAND_LANDMARKS} points when hand_present is True, "
                f"got {len(self.landmarks)}"
            )
        validated: list[tuple[float, float, float]] = []
        for idx, pt in enumerate(self.landmarks):
            if not isinstance(pt, (tuple, list)) or len(pt) != 3:
                raise ValueError(f"landmarks[{idx}] must be a 3-element (x, y, z) sequence")
            x = _require_finite_float(pt[0], f"landmarks[{idx}].x")
            y = _require_finite_float(pt[1], f"landmarks[{idx}].y")
            z = _require_finite_float(pt[2], f"landmarks[{idx}].z")
            if not (-10.0 <= x <= 10.0 and -10.0 <= y <= 10.0 and -10.0 <= z <= 10.0):
                raise ValueError(f"landmarks[{idx}] coordinates out of valid range [-10, 10]: {(x, y, z)}")
            validated.append((x, y, z))
        object.__setattr__(self, "landmarks", tuple(validated))

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "hand_landmarks",
            "device_id": self.device_id,
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "source": self.source,
            "hand_present": self.hand_present,
            "handedness": self.handedness,
            "detector_confidence": round(self.detector_confidence, 5),
            "landmarks": [[round(c, 6) for c in pt] for pt in self.landmarks],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HandLandmarkFrameMessage:
        if not isinstance(data, dict):
            raise ValueError("HandLandmarkFrameMessage payload must be a JSON object")
        if data.get("type") not in (None, "hand_landmarks"):
            raise ValueError(f"Unexpected message type: {data.get('type')!r}")
        raw_landmarks = data.get("landmarks", [])
        if not isinstance(raw_landmarks, list):
            raise ValueError("landmarks must be a list")
        landmarks = tuple(
            (
                _require_finite_float(pt[0], f"landmarks[{i}][0]"),
                _require_finite_float(pt[1], f"landmarks[{i}][1]"),
                _require_finite_float(pt[2], f"landmarks[{i}][2]"),
            )
            if isinstance(pt, (list, tuple)) and len(pt) == 3
            else (_ for _ in ()).throw(ValueError(f"landmarks[{i}] must be [x, y, z]"))
            for i, pt in enumerate(raw_landmarks)
        )
        return cls(
            device_id=_require_non_empty_str(data.get("device_id"), "device_id"),
            sequence=_require_non_negative_int(data.get("sequence"), "sequence"),
            timestamp=_require_finite_float(data.get("timestamp"), "timestamp"),
            source=_require_non_empty_str(data.get("source"), "source"),
            hand_present=_require_bool(data.get("hand_present"), "hand_present"),
            handedness=_require_non_empty_str(data.get("handedness", "Unknown"), "handedness"),
            detector_confidence=_require_finite_float(data.get("detector_confidence", 0.0), "detector_confidence"),
            landmarks=landmarks,
        )

    @classmethod
    def from_json(cls, raw: str | bytes) -> HandLandmarkFrameMessage:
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
    event_id: str = ""
    direction: str = ""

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
        if not isinstance(self.event_id, str):
            raise ValueError("event_id must be a string")
        if not isinstance(self.direction, str):
            raise ValueError("direction must be a string")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": "vision_event",
            "device_id": self.device_id,
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "gesture": self.gesture,
            "confidence": self.confidence,
            "player_present": self.player_present,
        }
        if self.event_id:
            payload["event_id"] = self.event_id
        if self.direction:
            payload["direction"] = self.direction
        return payload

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
            event_id=str(data.get("event_id", "")),
            direction=str(data.get("direction", "")),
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
