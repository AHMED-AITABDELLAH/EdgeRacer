"""Unit tests for Step 2: spatial wheel tracker, Virtual IMU, and existing CNN chain."""

from __future__ import annotations

import math
import unittest

import numpy as np

from vision_wheel.messages import HandObservation, TwoHandFrameMessage
from vision_wheel.tracking.virtual_imu import (
    GRAVITY,
    VirtualIMUSynthesizer,
    VirtualSteeringPipeline,
)
from vision_wheel.tracking.wheel_tracker import WheelTracker


def _make_hand(
    wrist_x: float,
    wrist_y: float,
    slot: str = "unknown",
    mp_handedness: str = "Unknown",
) -> HandObservation:
    lms = tuple((wrist_x + 0.001 * i, wrist_y - 0.001 * i, -0.002 * i) for i in range(21))
    return HandObservation(
        slot=slot,
        mediapipe_handedness=mp_handedness,
        confidence=0.98,
        landmarks=lms,
    )


def _make_frame(seq: int, ts: float, hands: tuple[HandObservation, ...]) -> TwoHandFrameMessage:
    return TwoHandFrameMessage(
        device_id="test_cam",
        sequence=seq,
        timestamp=ts,
        source="synthetic",
        hands=hands,
    )


class TestStep2TrackingAndVirtualIMU(unittest.TestCase):
    def test_wheel_angle_sign_convention(self) -> None:
        tracker = WheelTracker(max_steer_deg=32.0)

        # Level hands -> 0 steering
        st_flat = tracker.update(_make_frame(0, 0.0, (_make_hand(0.25, 0.60), _make_hand(0.75, 0.60))))
        self.assertEqual(st_flat.status, "tracking")
        self.assertAlmostEqual(st_flat.normalized_steering, 0.0, places=6)

        # Steer LEFT (counter-clockwise): left wrist lowers (larger y), right wrist raises (smaller y)
        dy = 0.50 * math.tan(math.radians(20.0))
        st_left = tracker.update(
            _make_frame(1, 0.03, (_make_hand(0.25, 0.60 + dy / 2.0), _make_hand(0.75, 0.60 - dy / 2.0)))
        )
        self.assertLess(st_left.normalized_steering, -0.5)

        # Steer RIGHT (clockwise): left wrist raises (smaller y), right wrist lowers (larger y)
        st_right = tracker.update(
            _make_frame(2, 0.06, (_make_hand(0.25, 0.60 - dy / 2.0), _make_hand(0.75, 0.60 + dy / 2.0)))
        )
        self.assertGreater(st_right.normalized_steering, 0.5)

    def test_spatial_tracking_ignores_mediapipe_handedness_flips(self) -> None:
        tracker = WheelTracker(max_steer_deg=32.0)
        dy = 0.50 * math.tan(math.radians(16.0))

        # Frame 0: normal labels
        s0 = tracker.update(
            _make_frame(
                0,
                0.0,
                (
                    _make_hand(0.25, 0.60 - dy / 2.0, slot="left", mp_handedness="Left"),
                    _make_hand(0.75, 0.60 + dy / 2.0, slot="right", mp_handedness="Right"),
                ),
            )
        )
        # Frame 1: MediaPipe flips both labels AND swaps list order
        s1 = tracker.update(
            _make_frame(
                1,
                0.033,
                (
                    _make_hand(0.75, 0.60 + dy / 2.0, slot="left", mp_handedness="Left"),
                    _make_hand(0.25, 0.60 - dy / 2.0, slot="right", mp_handedness="Right"),
                ),
            )
        )
        self.assertAlmostEqual(s0.normalized_steering, s1.normalized_steering, places=6)
        self.assertIsNotNone(s1.left_hand)
        self.assertIsNotNone(s1.right_hand)
        self.assertAlmostEqual(s1.left_hand.wrist_xy[0], 0.25, places=6)
        self.assertAlmostEqual(s1.right_hand.wrist_xy[0], 0.75, places=6)

    def test_dropout_hold_then_gentle_decay(self) -> None:
        tracker = WheelTracker(max_steer_deg=32.0, hold_duration_s=0.40, decay_tau_s=0.35)
        dy = 0.50 * math.tan(math.radians(24.0))
        st0 = tracker.update(
            _make_frame(0, 0.0, (_make_hand(0.25, 0.60 - dy / 2.0), _make_hand(0.75, 0.60 + dy / 2.0)))
        )
        self.assertEqual(st0.status, "tracking")
        self.assertGreater(st0.normalized_steering, 0.7)

        # 0.20s dropout -> must HOLD exact steering
        st_hold = tracker.update(_make_frame(1, 0.20, ()))
        self.assertEqual(st_hold.status, "hold")
        self.assertAlmostEqual(st_hold.normalized_steering, st0.normalized_steering, places=6)

        # 0.60s dropout -> must DECAY smoothly toward 0
        st_decay1 = tracker.update(_make_frame(2, 0.60, ()))
        self.assertEqual(st_decay1.status, "decay")
        self.assertGreater(st_decay1.normalized_steering, 0.0)
        self.assertLess(st_decay1.normalized_steering, st0.normalized_steering)

        # 1.20s dropout -> decayed further
        st_decay2 = tracker.update(_make_frame(3, 1.20, ()))
        self.assertEqual(st_decay2.status, "decay")
        self.assertGreater(st_decay2.normalized_steering, 0.0)
        self.assertLess(st_decay2.normalized_steering, st_decay1.normalized_steering)

    def test_crossed_wrists_hold_instead_of_spiking(self) -> None:
        tracker = WheelTracker(max_steer_deg=32.0, min_wrist_dx=0.08)
        s0 = tracker.update(_make_frame(0, 0.0, (_make_hand(0.25, 0.60), _make_hand(0.75, 0.60))))
        self.assertEqual(s0.status, "tracking")
        # Hands cross very close together (dx = 0.04 < 0.08)
        s1 = tracker.update(_make_frame(1, 0.05, (_make_hand(0.48, 0.55), _make_hand(0.52, 0.65))))
        self.assertEqual(s1.status, "hold")
        self.assertAlmostEqual(s1.normalized_steering, s0.normalized_steering, places=6)

    def test_virtual_imu_physics_matches_simulator_convention(self) -> None:
        imu = VirtualIMUSynthesizer(sample_rate_hz=100, window_samples=100, max_steer_deg=32.0)

        # Neutral frame: gravity purely along +X
        imu.step(0.0, 0.0)
        win = imu.get_window()
        self.assertEqual(win.shape, (100, 6))
        np.testing.assert_allclose(win[-1, 0:3], [0.0, 0.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(win[-1, 3:6], [GRAVITY, 0.0, 0.0], atol=1e-4)

        # Steer LEFT (steering < 0): gyro_z > 0, accel_y < 0 (matches physics_simulator.py)
        for k in range(1, 21):
            imu.step(k * 0.03, -0.8 * (k / 20.0))
        left_sample = imu.last_sample()
        self.assertGreater(left_sample[2], 0.0)
        self.assertLess(left_sample[4], -1.0)

        # Steer RIGHT (steering > 0): gyro_z < 0, accel_y > 0
        imu.reset()
        imu.step(0.0, 0.0)
        for k in range(1, 21):
            imu.step(k * 0.03, +0.8 * (k / 20.0))
        right_sample = imu.last_sample()
        self.assertLess(right_sample[2], 0.0)
        self.assertGreater(right_sample[4], 1.0)

    def test_virtual_steering_pipeline_with_existing_cnn(self) -> None:
        pipe = VirtualSteeringPipeline(max_steer_deg=32.0)

        # 1. Neutral steady hold
        last_neutral = None
        for i in range(15):
            last_neutral = pipe.process_frame(
                _make_frame(i, i * 0.033, (_make_hand(0.25, 0.60), _make_hand(0.75, 0.60)))
            )
        self.assertIsNotNone(last_neutral)
        self.assertLess(abs(last_neutral.smooth_steering), 0.15)

        # 2. Ramp to steering LEFT (-26 deg)
        dy = 0.50 * math.tan(math.radians(26.0))
        last_left = None
        for i in range(15, 45):
            last_left = pipe.process_frame(
                _make_frame(
                    i,
                    i * 0.033,
                    (_make_hand(0.25, 0.60 + dy / 2.0), _make_hand(0.75, 0.60 - dy / 2.0)),
                )
            )
        self.assertIsNotNone(last_left)
        self.assertLess(last_left.smooth_steering, -0.5)
        self.assertGreaterEqual(last_left.cnn_latency_ms, 0.0)

        # 3. Ramp to steering RIGHT (+26 deg)
        last_right = None
        for i in range(45, 90):
            last_right = pipe.process_frame(
                _make_frame(
                    i,
                    i * 0.033,
                    (_make_hand(0.25, 0.60 - dy / 2.0), _make_hand(0.75, 0.60 + dy / 2.0)),
                )
            )
        self.assertIsNotNone(last_right)
        self.assertGreater(last_right.smooth_steering, 0.5)


if __name__ == "__main__":
    unittest.main()
