"""Tests for 3D neutral calibration."""

from __future__ import annotations

import unittest
import numpy as np

from edge_node.preprocessing.calibration import (
    CANONICAL_GRAVITY_DIR,
    NeutralCalibrator,
    rotation_matrix_between_vectors,
)


class TestCalibration(unittest.TestCase):
    def test_rotation_aligns_arbitrary_grip_to_canonical(self) -> None:
        # Simulate a player holding the phone tilted 30 deg differently
        tilted = np.array([7.5, -2.0, -5.8], dtype=np.float64)
        rot = rotation_matrix_between_vectors(tilted, CANONICAL_GRAVITY_DIR)
        aligned = rot @ (tilted / np.linalg.norm(tilted))
        np.testing.assert_allclose(aligned, CANONICAL_GRAVITY_DIR, atol=1e-6)

    def test_calibrator_removes_gyro_bias_and_aligns_accel(self) -> None:
        rng = np.random.default_rng(0)
        neutral = np.zeros((50, 6), dtype=np.float32)
        neutral[:, 0:3] = np.array([0.05, -0.03, 0.02], dtype=np.float32) + rng.normal(0, 0.001, (50, 3))
        neutral[:, 3:6] = np.array([8.0, -1.5, -5.4], dtype=np.float32) + rng.normal(0, 0.01, (50, 3))

        cal = NeutralCalibrator()
        cal.fit(neutral)
        self.assertTrue(cal.is_calibrated)

        transformed = cal.transform(neutral)
        np.testing.assert_allclose(np.median(transformed[:, 0:3], axis=0), 0.0, atol=0.01)
        acc_dir = np.median(transformed[:, 3:6], axis=0)
        acc_dir /= np.linalg.norm(acc_dir)
        np.testing.assert_allclose(acc_dir, CANONICAL_GRAVITY_DIR, atol=0.01)


if __name__ == "__main__":
    unittest.main()
