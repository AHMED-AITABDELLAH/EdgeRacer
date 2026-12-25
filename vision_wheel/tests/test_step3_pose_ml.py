"""Unit tests for Step 3: 3D pose features, dataset builder, and quantized 5-class TFLite MLP."""

from __future__ import annotations

import unittest

import numpy as np

from vision_wheel.config import STATIC_POSE_CLASSES
from vision_wheel.ml.dataset_builder import DEFAULT_DATASET_PATH
from vision_wheel.ml.features import (
    FEATURE_DIM,
    extract_hand_features_from_array,
    mirror_hand_landmarks,
)
from vision_wheel.ml.train_pose_model import (
    DEFAULT_NORM_PATH,
    DEFAULT_QUANT_MODEL_PATH,
    TFLitePoseClassifier,
)


def _synthetic_landmarks() -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float32)
    for i in range(1, 21):
        pts[i] = [0.5 + 0.015 * (i % 5 - 2), 0.6 - 0.025 * (i // 5), -0.01 * (i % 4)]
    pts[0] = [0.5, 0.6, 0.0]
    pts[9] = [0.5, 0.45, 0.0]
    return pts


class TestStep3PoseML(unittest.TestCase):
    def test_feature_dim_and_mirror_invariance(self) -> None:
        lms = _synthetic_landmarks()
        feats = extract_hand_features_from_array(lms)
        self.assertEqual(feats.shape, (FEATURE_DIM,))
        self.assertTrue(np.isfinite(feats).all())

        mirrored = mirror_hand_landmarks(lms)
        feats_m = extract_hand_features_from_array(mirrored)
        # First 60 dims are (x, y, z) for landmarks 1..20 -> x negates, y and z match
        np.testing.assert_allclose(feats_m[0:60:3], -feats[0:60:3], atol=1e-5)
        np.testing.assert_allclose(feats_m[1:60:3], feats[1:60:3], atol=1e-5)
        np.testing.assert_allclose(feats_m[2:60:3], feats[2:60:3], atol=1e-5)
        # Last 17 engineered dims (distances, z-depth, vertical cosines) are mirror-invariant
        np.testing.assert_allclose(feats_m[60:], feats[60:], atol=1e-5)

    def test_dataset_and_quantized_model_if_built(self) -> None:
        if not DEFAULT_DATASET_PATH.exists() or not DEFAULT_QUANT_MODEL_PATH.exists():
            self.skipTest("Run dataset_builder and train_pose_model first")

        with np.load(DEFAULT_DATASET_PATH, allow_pickle=False) as data:
            X_test = data["X_test"].astype(np.float32)
            y_test = data["y_test"].astype(np.int64)
            classes = tuple(str(c) for c in data["classes"])

        self.assertEqual(classes, STATIC_POSE_CLASSES)
        self.assertEqual(X_test.shape[1], FEATURE_DIM)
        self.assertGreater(len(X_test), 0)

        clf = TFLitePoseClassifier(
            model_path=DEFAULT_QUANT_MODEL_PATH,
            norm_path=DEFAULT_NORM_PATH,
        )
        correct = 0
        for x, y_true in zip(X_test, y_test):
            probs = clf.predict_probs(x)
            self.assertEqual(probs.shape, (len(STATIC_POSE_CLASSES),))
            self.assertAlmostEqual(float(probs.sum()), 1.0, places=3)
            if int(np.argmax(probs)) == int(y_true):
                correct += 1
        acc = correct / len(y_test)
        self.assertGreaterEqual(acc, 0.90, f"Expected test acc >= 90%, got {100*acc:.2f}%")


if __name__ == "__main__":
    unittest.main()
