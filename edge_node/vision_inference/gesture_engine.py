"""Temporal debouncer, priority deactivation, one-shot event state machine, and swirl fusion."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from edge_node.preprocessing.landmarks import extract_palm_anchor, normalize_landmarks
from edge_node.vision_inference.classifier import TFLiteGestureClassifier
from edge_node.vision_inference.swirl import SwirlConfig, SwirlEvent, SwirlTrajectoryRecognizer
from shared.config import STALE_VISION_TIMEOUT_S, STATIC_GESTURES
from shared.messages import HandLandmarkFrameMessage


class StaticGestureClassifier(Protocol):
    def predict_probs_normalized(self, norm_pts: np.ndarray) -> np.ndarray:
        ...


@dataclass(frozen=True)
class VisionEngineConfig:
    confidence_threshold: float = 0.75
    window_n: int = 5
    stable_k: int = 4
    fist_window_n: int = 3
    fist_stable_k: int = 2
    release_none_k: int = 2
    nitro_cooldown_s: float = 1.0
    drift_cooldown_s: float = 0.8
    stale_timeout_s: float = STALE_VISION_TIMEOUT_S


@dataclass(frozen=True)
class VisionDecision:
    debounced_gesture: str
    confidence: float
    hand_present: bool
    probs: dict[str, float]
    activate_event: bool = False
    deactivate_event: bool = False
    nitro_event: bool = False
    drift_event: bool = False
    swirl_event: SwirlEvent | None = None
    vision_status: str = "active"


class VisionGestureEngine:
    """Combines static pose classification, K-of-N debouncing, re-arm/cooldown, and SWIRL tracking."""

    def __init__(
        self,
        classifier: StaticGestureClassifier | None = None,
        config: VisionEngineConfig | None = None,
        swirl_config: SwirlConfig | None = None,
    ) -> None:
        self.classifier: StaticGestureClassifier = classifier or TFLiteGestureClassifier()
        self.config = config or VisionEngineConfig()
        self.swirl = SwirlTrajectoryRecognizer(swirl_config)

        self._history: deque[str] = deque(maxlen=max(self.config.window_n, self.config.fist_window_n))
        self._open_armed: bool = True
        self._nitro_armed: bool = True
        self._drift_armed: bool = True
        self._last_nitro_t: float = -1e9
        self._last_drift_t: float = -1e9
        self._last_rx_monotonic: float = 0.0
        self._has_ever_received: bool = False

    def reset(self) -> None:
        self._history.clear()
        self._open_armed = True
        self._nitro_armed = True
        self._drift_armed = True
        self.swirl.reset()

    def status_at(self, now_monotonic: float) -> str:
        if not self._has_ever_received:
            return "waiting"
        age = now_monotonic - self._last_rx_monotonic
        if age > self.config.stale_timeout_s * 2.5:
            return "disconnected"
        if age > self.config.stale_timeout_s:
            return "stale"
        return "active"

    def process_landmark_frame(
        self,
        frame: HandLandmarkFrameMessage,
        controller_active: bool,
        now_monotonic: float | None = None,
    ) -> VisionDecision:
        """Run static classification + temporal debouncing + SWIRL recognition on one landmark frame."""
        self._has_ever_received = True
        self._last_rx_monotonic = frame.timestamp if now_monotonic is None else now_monotonic

        if not frame.hand_present:
            probs = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            return self.process_probabilities(
                probs=probs,
                hand_present=False,
                timestamp=frame.timestamp,
                controller_active=controller_active,
                landmarks=None,
                handedness=frame.handedness,
            )

        norm_pts = normalize_landmarks(frame.landmarks, handedness=frame.handedness, mirror_left=True)
        probs = self.classifier.predict_probs_normalized(norm_pts)
        return self.process_probabilities(
            probs=probs,
            hand_present=True,
            timestamp=frame.timestamp,
            controller_active=controller_active,
            landmarks=np.asarray(frame.landmarks, dtype=np.float32),
            handedness=frame.handedness,
        )

    def process_probabilities(
        self,
        probs: np.ndarray | dict[str, float],
        hand_present: bool,
        timestamp: float,
        controller_active: bool,
        landmarks: np.ndarray | None = None,
        handedness: str = "Unknown",
    ) -> VisionDecision:
        """Apply K-of-N debouncing, priority deactivation, re-arm/cooldown, and SWIRL tracking."""
        if isinstance(probs, dict):
            prob_vec = np.array([float(probs.get(cls, 0.0)) for cls in STATIC_GESTURES], dtype=np.float32)
        else:
            prob_vec = np.asarray(probs, dtype=np.float32)
        prob_map = {cls: round(float(prob_vec[i]), 4) for i, cls in enumerate(STATIC_GESTURES)}

        if not hand_present:
            raw_label = "NONE"
            raw_conf = 1.0
            prob_map = {cls: (1.0 if cls == "NONE" else 0.0) for cls in STATIC_GESTURES}
        else:
            top_idx = int(np.argmax(prob_vec))
            raw_conf = float(prob_vec[top_idx])
            raw_label = STATIC_GESTURES[top_idx] if raw_conf >= self.config.confidence_threshold else "NONE"

        self._history.append(raw_label)
        hist = list(self._history)

        # Re-arm one-shot gestures only after returning to NONE for release_none_k frames
        none_tail = hist[-self.config.release_none_k :]
        if len(none_tail) >= self.config.release_none_k and all(g == "NONE" for g in none_tail):
            self._open_armed = True
            self._nitro_armed = True
            self._drift_armed = True

        # 1. Highest priority: CLOSED_FIST immediate deactivation
        fist_tail = hist[-self.config.fist_window_n :]
        if fist_tail.count("CLOSED_FIST") >= self.config.fist_stable_k:
            self.swirl.reset()
            return VisionDecision(
                debounced_gesture="CLOSED_FIST",
                confidence=prob_map["CLOSED_FIST"],
                hand_present=hand_present,
                probs=prob_map,
                deactivate_event=True,
                vision_status="active",
            )

        # 2. Dynamic SWIRL trajectory (independent of static pose classifier)
        swirl_event: SwirlEvent | None = None
        if hand_present and landmarks is not None:
            ax, ay, scale = extract_palm_anchor(landmarks)
            swirl_event = self.swirl.update(
                timestamp=timestamp,
                hand_present=True,
                anchor_x=ax,
                anchor_y=ay,
                palm_scale=scale,
                handedness=handedness,
            )
        else:
            self.swirl.update(timestamp=timestamp, hand_present=False)

        # 3. Debounced static gestures (K-of-N)
        recent = hist[-self.config.window_n :]
        debounced = "NONE"
        debounced_conf = prob_map["NONE"]
        for candidate in ("OPEN_PALM", "THUMBS_UP", "PEACE_SIGN"):
            if recent.count(candidate) >= self.config.stable_k:
                debounced = candidate
                debounced_conf = prob_map[candidate]
                break

        activate_event = False
        nitro_event = False
        drift_event = False

        if debounced == "OPEN_PALM" and not controller_active and self._open_armed:
            activate_event = True
            self._open_armed = False
        elif debounced == "THUMBS_UP" and controller_active and self._nitro_armed:
            if (timestamp - self._last_nitro_t) >= self.config.nitro_cooldown_s:
                nitro_event = True
                self._nitro_armed = False
                self._last_nitro_t = timestamp
        elif debounced == "PEACE_SIGN" and controller_active and self._drift_armed:
            if (timestamp - self._last_drift_t) >= self.config.drift_cooldown_s:
                drift_event = True
                self._drift_armed = False
                self._last_drift_t = timestamp

        if swirl_event is not None:
            debounced = "SWIRL"
            debounced_conf = swirl_event.confidence

        return VisionDecision(
            debounced_gesture=debounced,
            confidence=debounced_conf,
            hand_present=hand_present,
            probs=prob_map,
            activate_event=activate_event,
            deactivate_event=False,
            nitro_event=nitro_event,
            drift_event=drift_event,
            swirl_event=swirl_event,
            vision_status="active",
        )
