"""Typed, strictly validated message schemas for two-hand vision_wheel capture."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from vision_wheel.config import (
    MAX_HANDS,
    NUM_HAND_LANDMARKS,
    VALID_HANDEDNESS,
    VALID_SLOTS,
    VALID_SOURCES,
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


@dataclass(frozen=True)
class HandObservation:
    """Single detected hand with 21 3D landmarks and spatial slot assignment."""

    slot: str  # "left", "right", or "unknown" (spatial screen side, not raw MediaPipe label)
    mediapipe_handedness: str  # "Left", "Right", or "Unknown"
    confidence: float
    landmarks: tuple[tuple[float, float, float], ...]

    def __post_init__(self) -> None:
        if self.slot not in VALID_SLOTS:
            raise ValueError(f"slot must be one of {VALID_SLOTS}, got {self.slot!r}")
        if self.mediapipe_handedness not in VALID_HANDEDNESS:
            raise ValueError(
                f"mediapipe_handedness must be one of {VALID_HANDEDNESS}, got {self.mediapipe_handedness!r}"
            )
        conf = _require_finite_float(self.confidence, "confidence")
        if not 0.0 <= conf <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {conf}")
        if len(self.landmarks) != NUM_HAND_LANDMARKS:
            raise ValueError(f"Expected {NUM_HAND_LANDMARKS} landmarks, got {len(self.landmarks)}")

        validated: list[tuple[float, float, float]] = []
        for idx, pt in enumerate(self.landmarks):
            if not isinstance(pt, (tuple, list)) or len(pt) != 3:
                raise ValueError(f"landmarks[{idx}] must be a 3-element (x, y, z) sequence")
            x = _require_finite_float(pt[0], f"landmarks[{idx}].x")
            y = _require_finite_float(pt[1], f"landmarks[{idx}].y")
            z = _require_finite_float(pt[2], f"landmarks[{idx}].z")
            if not (-10.0 <= x <= 10.0 and -10.0 <= y <= 10.0 and -10.0 <= z <= 10.0):
                raise ValueError(f"landmarks[{idx}] out of range [-10, 10]: {(x, y, z)}")
            validated.append((x, y, z))
        object.__setattr__(self, "landmarks", tuple(validated))

    @property
    def wrist_xy(self) -> tuple[float, float]:
        return self.landmarks[0][0], self.landmarks[0][1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot": self.slot,
            "mediapipe_handedness": self.mediapipe_handedness,
            "confidence": round(self.confidence, 5),
            "landmarks": [[round(c, 6) for c in pt] for pt in self.landmarks],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HandObservation:
        if not isinstance(data, dict):
            raise ValueError("HandObservation payload must be an object")
        raw_lms = data.get("landmarks")
        if not isinstance(raw_lms, list):
            raise ValueError("landmarks must be a list")
        lms = tuple(
            (
                _require_finite_float(pt[0], f"landmarks[{i}][0]"),
                _require_finite_float(pt[1], f"landmarks[{i}][1]"),
                _require_finite_float(pt[2], f"landmarks[{i}][2]"),
            )
            if isinstance(pt, (list, tuple)) and len(pt) == 3
            else (_ for _ in ()).throw(ValueError(f"landmarks[{i}] must be [x, y, z]"))
            for i, pt in enumerate(raw_lms)
        )
        return cls(
            slot=_require_non_empty_str(data.get("slot", "unknown"), "slot"),
            mediapipe_handedness=_require_non_empty_str(
                data.get("mediapipe_handedness", "Unknown"), "mediapipe_handedness"
            ),
            confidence=_require_finite_float(data.get("confidence", 0.0), "confidence"),
            landmarks=lms,
        )


@dataclass(frozen=True)
class TwoHandFrameMessage:
    """Timestamped, sequenced 0..2 hand landmark frame for vision_wheel."""

    device_id: str
    sequence: int
    timestamp: float
    source: str
    hands: tuple[HandObservation, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty_str(self.device_id, "device_id")
        _require_non_negative_int(self.sequence, "sequence")
        _require_finite_float(self.timestamp, "timestamp")
        if self.source not in VALID_SOURCES:
            raise ValueError(f"source must be one of {VALID_SOURCES}, got {self.source!r}")
        if len(self.hands) > MAX_HANDS:
            raise ValueError(f"hands cannot exceed {MAX_HANDS}, got {len(self.hands)}")
        for idx, hand in enumerate(self.hands):
            if not isinstance(hand, HandObservation):
                raise ValueError(f"hands[{idx}] must be a HandObservation")

    @property
    def num_hands(self) -> int:
        return len(self.hands)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "two_hand_landmarks",
            "device_id": self.device_id,
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "source": self.source,
            "hands": [h.to_dict() for h in self.hands],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TwoHandFrameMessage:
        if not isinstance(data, dict):
            raise ValueError("TwoHandFrameMessage payload must be an object")
        if data.get("type") not in (None, "two_hand_landmarks"):
            raise ValueError(f"Unexpected message type: {data.get('type')!r}")
        raw_hands = data.get("hands", [])
        if not isinstance(raw_hands, list):
            raise ValueError("hands must be a list")
        return cls(
            device_id=_require_non_empty_str(data.get("device_id"), "device_id"),
            sequence=_require_non_negative_int(data.get("sequence"), "sequence"),
            timestamp=_require_finite_float(data.get("timestamp"), "timestamp"),
            source=_require_non_empty_str(data.get("source"), "source"),
            hands=tuple(HandObservation.from_dict(item) for item in raw_hands),
        )

    @classmethod
    def from_json(cls, raw: str | bytes) -> TwoHandFrameMessage:
        try:
            data = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON: {exc}") from exc
        return cls.from_dict(data)
