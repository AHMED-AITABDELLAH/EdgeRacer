"""Tests for the 3D rigid-body physics IMU simulator."""

from __future__ import annotations

import unittest
import numpy as np

from ml.data_generation.physics_simulator import SimulatorParams, generate_recording


class TestPhysicsSimulator(unittest.TestCase):
    def test_recording_shape_range_and_gravity_norm(self) -> None:
        sensor, targets, combos = generate_recording(seed=42, params=SimulatorParams(duration_s=60.0))
        self.assertEqual(sensor.shape, (6000, 6))
        self.assertEqual(targets.shape, (6000, 2))
        self.assertEqual(combos.shape, (6000,))
        self.assertTrue(np.isfinite(sensor).all())
        self.assertTrue(np.isfinite(targets).all())
        self.assertGreaterEqual(float(targets.min()), -1.0)
        self.assertLessEqual(float(targets.max()), 1.0)

        # Gravity norm during stationary neutral segments should be close to 9.81 m/s^2
        neutral_mask = combos == "NONE+NONE"
        self.assertGreater(int(neutral_mask.sum()), 100)
        acc_norms = np.linalg.norm(sensor[neutral_mask, 3:6], axis=1)
        self.assertAlmostEqual(float(np.median(acc_norms)), 9.81, delta=0.6)

    def test_steering_and_longitudinal_signs_match_real_phyphox(self) -> None:
        # Generate several recordings and verify physical sign correlations
        sensors, targets_list, combos_list = [], [], []
        for s in range(10):
            x, y, c = generate_recording(seed=100 + s)
            sensors.append(x)
            targets_list.append(y)
            combos_list.append(c)
        sensor = np.vstack(sensors)
        targets = np.vstack(targets_list)
        combos = np.concatenate(combos_list)

        # All 9 combinations must appear
        unique_combos = set(combos.tolist())
        expected = {
            "NONE+NONE", "LEFT+NONE", "RIGHT+NONE",
            "NONE+BRAKE", "NONE+ACCEL",
            "LEFT+BRAKE", "RIGHT+BRAKE", "LEFT+ACCEL", "RIGHT+ACCEL",
        }
        self.assertEqual(unique_combos, expected)

        # Steer left (target < -0.5) -> accel_y < 0; Steer right (target > 0.5) -> accel_y > 0
        left_mask = targets[:, 0] < -0.5
        right_mask = targets[:, 0] > 0.5
        self.assertLess(float(np.median(sensor[left_mask, 4])), -1.5)
        self.assertGreater(float(np.median(sensor[right_mask, 4])), 1.5)

        # Pull/Brake (target < -0.5) -> accel_z strongly negative; Push/Accel (target > 0.5) -> accel_z positive
        brake_mask = targets[:, 1] < -0.5
        accel_mask = targets[:, 1] > 0.5
        self.assertLess(float(np.median(sensor[brake_mask, 5])), -3.5)
        self.assertGreater(float(np.median(sensor[accel_mask, 5])), 1.0)


if __name__ == "__main__":
    unittest.main()
