"""Automated verification tests for the Step 7.3 synthetic vision dataset, baseline, and quantized MLP."""

from __future__ import annotations

import json
import time
import unittest

import numpy as np

from edge_node.vision_inference.classifier import (
    DEFAULT_VISION_NORM_PATH,
    DEFAULT_VISION_TFLITE_PATH,
    GeometricGestureClassifier,
    TFLiteGestureClassifier,
)
from ml.data_generation.vision_simulator import generate_static_session
from shared.config import PROJECT_ROOT, STATIC_GESTURES

RESULTS_DIR = PROJECT_ROOT / "ml" / "evaluation" / "results"


class TestVisionModelPipeline(unittest.TestCase):
    def test_quantized_vision_tflite_artifacts_and_latency(self) -> None:
        self.assertTrue(DEFAULT_VISION_TFLITE_PATH.exists(), "Missing quantized vision TFLite model")
        self.assertTrue(DEFAULT_VISION_NORM_PATH.exists(), "Missing vision normalization stats")
        self.assertLess(DEFAULT_VISION_TFLITE_PATH.stat().st_size / 1024.0, 50.0)

        clf = TFLiteGestureClassifier()
        dummy = np.zeros((21, 3), dtype=np.float32)
        for _ in range(10):
            clf.predict_probs_normalized(dummy)

        t0 = time.perf_counter()
        for _ in range(200):
            probs = clf.predict_probs_normalized(dummy)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 200.0

        self.assertEqual(probs.shape, (len(STATIC_GESTURES),))
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=4)
        self.assertLess(avg_ms, 1.0, f"Vision TFLite CPU latency too high: {avg_ms:.3f} ms")

    def test_held_out_evaluation_report_and_model_selection(self) -> None:
        report_path = RESULTS_DIR / "vision_evaluation_report.json"
        self.assertTrue(report_path.exists())
        report = json.loads(report_path.read_text(encoding="utf-8"))

        geo = report["geometric_baseline"]
        mlp = report["tflite_mlp_quant"]
        self.assertGreaterEqual(geo["macro_f1"], 0.90)
        self.assertGreaterEqual(mlp["macro_f1"], 0.97)
        self.assertGreaterEqual(mlp["macro_f1"], geo["macro_f1"])
        self.assertEqual(report["selected_model"], "tflite_mlp_quant")
        self.assertLessEqual(mlp["false_activation_probe"]["false_activations_per_min"], 1.0)

    def test_unseen_synthetic_sessions_both_hands(self) -> None:
        mlp = TFLiteGestureClassifier()
        geo = GeometricGestureClassifier()
        for idx, label in enumerate(STATIC_GESTURES):
            for hand in ("Right", "Left"):
                frames = generate_static_session(
                    session_id=5000 + idx * 2 + (0 if hand == "Right" else 1),
                    label=label,
                    n_frames=20,
                    seed=7777 + idx * 10 + (0 if hand == "Right" else 1),
                    handedness=hand,
                    none_submode="driving_grip" if label == "NONE" else None,
                )
                mlp_preds = [mlp.predict(m.landmarks, handedness=m.handedness)[0] for m, _ in frames]
                geo_preds = [geo.predict(m.landmarks, handedness=m.handedness)[0] for m, _ in frames]
                self.assertGreaterEqual(mlp_preds.count(label), 18, f"MLP failed on {label} ({hand}): {mlp_preds}")
                self.assertGreaterEqual(geo_preds.count(label), 15, f"Geo failed on {label} ({hand}): {geo_preds}")


if __name__ == "__main__":
    unittest.main()
