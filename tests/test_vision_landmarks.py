"""Step 7.2 tests: landmark validation, translation/scale invariance, and left/right mirroring."""

from __future__ import annotations

import math
import unittest

import numpy as np

from edge_node.preprocessing.landmarks import (
    extract_geometric_features,
    extract_palm_anchor,
    normalize_landmarks,
    normalize_landmarks_flat,
    validate_landmarks,
)
from ml.data_generation.vision_simulator import HandPoseParams, synthesize_hand_landmarks


class TestVisionLandmarks(unittest.TestCase):
    def _sample_pose(self) -> HandPoseParams:
        return HandPoseParams(
            index=(0.1, 0.1, 0.05, -0.2),
            middle=(0.1, 0.1, 0.05, 0.0),
            ring=(0.1, 0.1, 0.05, 0.15),
            pinky=(0.1, 0.1, 0.05, 0.3),
            thumb=(0.8, 0.1, 0.05, 0.0),
        )

    def test_translation_and_scale_invariance(self) -> None:
        pose = self._sample_pose()
        pts_a = synthesize_hand_landmarks(pose, handedness="Right", center_xy=(0.30, 0.40), palm_scale_img=0.10, noise_std=0.0)
        pts_b = synthesize_hand_landmarks(pose, handedness="Right", center_xy=(0.75, 0.80), palm_scale_img=0.22, noise_std=0.0)

        norm_a = normalize_landmarks(pts_a, handedness="Right")
        norm_b = normalize_landmarks(pts_b, handedness="Right")
        np.testing.assert_allclose(norm_a[0], [0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(norm_a, norm_b, atol=1e-5)
        self.assertEqual(normalize_landmarks_flat(pts_a, "Right").shape, (63,))

    def test_left_right_mirror_normalization(self) -> None:
        pose = self._sample_pose()
        pts_r = synthesize_hand_landmarks(pose, handedness="Right", center_xy=(0.5, 0.6), palm_scale_img=0.14, noise_std=0.0)
        pts_l = synthesize_hand_landmarks(pose, handedness="Left", center_xy=(0.5, 0.6), palm_scale_img=0.14, noise_std=0.0)

        norm_r = normalize_landmarks(pts_r, handedness="Right", mirror_left=True)
        norm_l = normalize_landmarks(pts_l, handedness="Left", mirror_left=True)
        np.testing.assert_allclose(norm_r, norm_l, atol=1e-5)

    def test_rejects_invalid_shapes_nan_inf_and_degenerate_scale(self) -> None:
        with self.assertRaises(ValueError):
            validate_landmarks(np.zeros((20, 3), dtype=np.float32))
        bad = np.zeros((21, 3), dtype=np.float32)
        bad[5, 1] = math.nan
        with self.assertRaises(ValueError):
            validate_landmarks(bad)
        bad[5, 1] = math.inf
        with self.assertRaises(ValueError):
            validate_landmarks(bad)
        with self.assertRaises(ValueError):
            normalize_landmarks(np.zeros((21, 3), dtype=np.float32), handedness="Right")

    def test_palm_anchor_and_geometric_features(self) -> None:
        pose = self._sample_pose()
        pts = synthesize_hand_landmarks(pose, handedness="Right", center_xy=(0.42, 0.65), palm_scale_img=0.15, noise_std=0.0)
        ax, ay, scale = extract_palm_anchor(pts)
        self.assertGreater(scale, 0.05)
        self.assertTrue(0.3 < ax < 0.55)
        self.assertTrue(0.4 < ay < 0.7)

        feats = extract_geometric_features(normalize_landmarks(pts, "Right"))
        self.assertGreater(feats["index_ext_ratio"], 1.7)
        self.assertGreater(feats["middle_ext_ratio"], 1.7)
        self.assertGreater(feats["palm_up_cos"], 0.8)


if __name__ == "__main__":
    unittest.main()
