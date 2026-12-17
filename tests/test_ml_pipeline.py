"""Automated verification tests for the trained & quantized motion AI model."""

from __future__ import annotations

import json
import time
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

from edge_node.preprocessing.calibration import NeutralCalibrator
from iot_device.sensor_client.acquisition import load_phyphox_csv
from shared.config import PROJECT_ROOT, WINDOW_SAMPLES

MODELS_DIR = PROJECT_ROOT / "ml" / "models"
RESULTS_DIR = PROJECT_ROOT / "ml" / "evaluation" / "results"
REAL_DIR = PROJECT_ROOT / "ml" / "datasets" / "raw" / "real"


class TestMotionModelPipeline(unittest.TestCase):
    def test_quantized_tflite_artifacts_and_latency(self) -> None:
        tflite_path = MODELS_DIR / "motion_cnn_v2_quant.tflite"
        norm_path = MODELS_DIR / "motion_normalization_v2.npz"
        self.assertTrue(tflite_path.exists(), "Missing quantized TFLite model")
        self.assertTrue(norm_path.exists(), "Missing normalization stats")

        interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()
        in_idx = interpreter.get_input_details()[0]["index"]
        out_idx = interpreter.get_output_details()[0]["index"]

        dummy = np.zeros((1, WINDOW_SAMPLES, 6), dtype=np.float32)
        for _ in range(10):
            interpreter.set_tensor(in_idx, dummy)
            interpreter.invoke()

        t0 = time.perf_counter()
        for _ in range(100):
            interpreter.set_tensor(in_idx, dummy)
            interpreter.invoke()
            out = interpreter.get_tensor(out_idx)[0]
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

        self.assertEqual(out.shape, (3,))
        self.assertLess(avg_ms, 2.0, f"TFLite CPU latency too high: {avg_ms:.3f} ms")

    def test_held_out_metrics_within_target(self) -> None:
        metrics_path = RESULTS_DIR / "training_metrics.json"
        self.assertTrue(metrics_path.exists())
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertLess(metrics["test_steer_mae"], 0.12)
        self.assertLess(metrics["test_long_mae"], 0.15)
        self.assertLess(metrics["test_vel_mae"], 0.12)

    def test_real_phyphox_clips_steering_and_brake_accuracy(self) -> None:
        tflite_path = MODELS_DIR / "motion_cnn_v2_quant.tflite"
        norm_path = MODELS_DIR / "motion_normalization_v2.npz"
        interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()
        in_idx = interpreter.get_input_details()[0]["index"]
        out_idx = interpreter.get_output_details()[0]["index"]

        with np.load(norm_path, allow_pickle=False) as data:
            mean = data["mean"].astype(np.float32)
            std = data["std"].astype(np.float32)

        csv_files = sorted(REAL_DIR.glob("*.csv"))
        neu_file = next(f for f in csv_files if f.name.startswith("neutral_"))
        neu_arr = np.asarray([s.as_vector() for s in load_phyphox_csv(neu_file)], dtype=np.float32)
        cal = NeutralCalibrator()
        cal.fit(neu_arr[-200:])

        def run_clip(prefix: str) -> np.ndarray:
            f = next(p for p in csv_files if p.name.startswith(prefix))
            arr = cal.transform(np.asarray([s.as_vector() for s in load_phyphox_csv(f)], dtype=np.float32))
            preds = []
            for end in range(WINDOW_SAMPLES, len(arr) + 1, 5):
                win = ((arr[end - WINDOW_SAMPLES : end] - mean) / std)[None, ...]
                interpreter.set_tensor(in_idx, win)
                interpreter.invoke()
                preds.append(interpreter.get_tensor(out_idx)[0].copy())
            return np.asarray(preds, dtype=np.float32)

        neu_p = run_clip("neutral_")
        self.assertLess(abs(float(np.median(neu_p[-30:, 0]))), 0.10)
        self.assertLess(abs(float(np.median(neu_p[-30:, 1]))), 0.10)

        self.assertLess(float(np.median(run_clip("steer_left_hold_")[-30:, 0])), -0.35)
        self.assertGreater(float(np.median(run_clip("steer_right_hold_")[-30:, 0])), 0.45)

        pull_p = run_clip("pull_hold_")
        self.assertLess(abs(float(np.median(pull_p[-30:, 0]))), 0.22)
        self.assertLess(float(np.median(pull_p[-30:, 1])), -0.80)

        left_pull_p = run_clip("left_pull_")
        self.assertLess(float(np.median(left_pull_p[-30:, 0])), -0.40)
        self.assertLess(float(np.median(left_pull_p[-30:, 1])), -0.65)

        right_pull_p = run_clip("right_pull_")
        self.assertGreater(float(np.median(right_pull_p[-30:, 0])), 0.55)
        self.assertLess(float(np.median(right_pull_p[-30:, 1])), -0.80)

        self.assertLess(float(np.median(run_clip("left_push_")[-30:, 0])), -0.65)
        self.assertGreater(float(np.median(run_clip("right_push_")[-30:, 0])), 0.65)
        self.assertGreater(float(run_clip("push_hold_")[:, 1].max()), 0.50)


if __name__ == "__main__":
    unittest.main()
