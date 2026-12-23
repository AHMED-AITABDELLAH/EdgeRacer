"""Static hand-gesture classifiers: transparent geometric baseline and quantized TFLite MLP."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

import numpy as np
import tensorflow as tf

from edge_node.preprocessing.landmarks import (
    extract_geometric_features,
    normalize_landmarks,
    validate_landmarks,
)
from shared.config import LANDMARK_FEATURE_DIM, PROJECT_ROOT, STATIC_GESTURES

DEFAULT_VISION_TFLITE_PATH = PROJECT_ROOT / "ml" / "models" / "vision_mlp_v1_quant.tflite"
DEFAULT_VISION_NORM_PATH = PROJECT_ROOT / "ml" / "models" / "vision_normalization_v1.npz"


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return (exps / np.sum(exps)).astype(np.float32)


class GeometricGestureClassifier:
    """Transparent rule-based baseline over normalized 21-point hand landmarks."""

    def __init__(self) -> None:
        self.classes = STATIC_GESTURES
        self.last_latency_ms: float = 0.0

    def predict_probs_normalized(self, norm_pts: np.ndarray) -> np.ndarray:
        """Predict probability vector over ``STATIC_GESTURES`` from normalized ``(21, 3)`` landmarks."""
        t0 = time.perf_counter()
        pts = validate_landmarks(norm_pts)
        f = extract_geometric_features(pts)

        ext = [f["index_ext_ratio"], f["middle_ext_ratio"], f["ring_ext_ratio"], f["pinky_ext_ratio"]]
        straight = [f["index_straight"], f["middle_straight"], f["ring_straight"], f["pinky_straight"]]

        is_ext = [
            float(np.clip((e - 1.50) / 0.35, 0.0, 1.0)) * float(np.clip((s - 0.1) / 0.7, 0.0, 1.0))
            for e, s in zip(ext, straight)
        ]
        is_curled = [float(np.clip((1.05 - e) / 0.30, 0.0, 1.0)) for e in ext]

        thumb_out = float(np.clip((f["thumb_to_index_mcp"] - 0.82) / 0.22, 0.0, 1.0))
        thumb_tucked = float(np.clip((0.82 - f["thumb_to_index_mcp"]) / 0.22, 0.0, 1.0))
        thumb_up = float(np.clip((f["thumb_up_cos"] - 0.55) / 0.35, 0.0, 1.0))
        palm_upright = float(np.clip((f["palm_up_cos"] - 0.60) / 0.30, 0.0, 1.0))
        palm_sideways = float(np.clip((0.60 - abs(f["palm_up_cos"])) / 0.40, 0.0, 1.0))

        open_score = 4.8 * float(np.mean(is_ext)) + 1.4 * palm_upright + 0.8 * float(f["thumb_straight"] > 0.5)
        pointing_score = (
            3.8 * is_ext[0]
            + 2.4 * float(np.mean(is_curled[1:]))
            + 1.2 * thumb_tucked
            + 0.8 * palm_upright
        )
        thumbs_score = 3.8 * float(np.mean(is_curled)) + 2.4 * thumb_out + 2.2 * thumb_up + 1.2 * palm_sideways
        peace_score = (
            2.6 * is_ext[0]
            + 2.6 * is_ext[1]
            + 2.0 * is_curled[2]
            + 2.0 * is_curled[3]
            + 1.0 * float(np.clip(f["index_middle_spread"] / 0.35, 0.0, 1.0))
        ) - 3.0 * is_ext[2] - 3.0 * is_ext[3]

        none_score = 4.6
        logits = np.array([none_score, open_score, pointing_score, thumbs_score, peace_score], dtype=np.float64)
        probs = _softmax(logits * 1.6)
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        return probs

    def predict_probs(
        self,
        landmarks: np.ndarray | Sequence[Sequence[float]],
        handedness: str = "Right",
    ) -> np.ndarray:
        norm_pts = normalize_landmarks(landmarks, handedness=handedness, mirror_left=True)
        return self.predict_probs_normalized(norm_pts)

    def predict(
        self,
        landmarks: np.ndarray | Sequence[Sequence[float]],
        handedness: str = "Right",
    ) -> tuple[str, float, dict[str, float]]:
        probs = self.predict_probs(landmarks, handedness=handedness)
        idx = int(np.argmax(probs))
        prob_map = {cls: float(probs[i]) for i, cls in enumerate(self.classes)}
        return self.classes[idx], float(probs[idx]), prob_map


class TFLiteGestureClassifier:
    """Compact quantized TFLite MLP classifier over normalized 21-point hand landmarks."""

    def __init__(
        self,
        model_path: Path = DEFAULT_VISION_TFLITE_PATH,
        norm_path: Path = DEFAULT_VISION_NORM_PATH,
    ) -> None:
        self.interpreter = tf.lite.Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()
        self._in_idx = self.interpreter.get_input_details()[0]["index"]
        self._out_idx = self.interpreter.get_output_details()[0]["index"]

        with np.load(norm_path, allow_pickle=False) as data:
            self.mean = data["mean"].astype(np.float32)
            self.std = data["std"].astype(np.float32)
            self.classes = tuple(data["classes"].astype(str))
        if self.classes != STATIC_GESTURES:
            raise ValueError(f"Class mismatch: expected {STATIC_GESTURES}, got {self.classes}")
        if self.mean.shape != (LANDMARK_FEATURE_DIM,) or self.std.shape != (LANDMARK_FEATURE_DIM,):
            raise ValueError(f"Expected normalization shape ({LANDMARK_FEATURE_DIM},), got {self.mean.shape}")
        self.last_latency_ms: float = 0.0

    def predict_probs_normalized(self, norm_pts: np.ndarray) -> np.ndarray:
        """Predict probability vector over ``STATIC_GESTURES`` from normalized ``(21, 3)`` or ``(63,)`` landmarks."""
        flat = validate_landmarks(norm_pts).reshape(LANDMARK_FEATURE_DIM)
        x = ((flat - self.mean) / self.std)[None, ...].astype(np.float32)
        t0 = time.perf_counter()
        self.interpreter.set_tensor(self._in_idx, x)
        self.interpreter.invoke()
        probs = self.interpreter.get_tensor(self._out_idx)[0].astype(np.float32)
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        total = float(np.sum(probs))
        if total > 0.0:
            probs = probs / total
        return probs

    def predict_probs(
        self,
        landmarks: np.ndarray | Sequence[Sequence[float]],
        handedness: str = "Right",
    ) -> np.ndarray:
        norm_pts = normalize_landmarks(landmarks, handedness=handedness, mirror_left=True)
        return self.predict_probs_normalized(norm_pts)

    def predict(
        self,
        landmarks: np.ndarray | Sequence[Sequence[float]],
        handedness: str = "Right",
    ) -> tuple[str, float, dict[str, float]]:
        probs = self.predict_probs(landmarks, handedness=handedness)
        idx = int(np.argmax(probs))
        prob_map = {cls: float(probs[i]) for i, cls in enumerate(self.classes)}
        return self.classes[idx], float(probs[idx]), prob_map
