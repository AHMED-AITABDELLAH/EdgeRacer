"""Unit and end-to-end integration tests for edge_node and destination."""

from __future__ import annotations

import time
import unittest

import numpy as np

from destination.game_controller.keyboard_backend import MockKeyBackend
from destination.game_controller.mapper import GameControlMapper, MapperConfig
from destination.receiver.control_receiver import ControlUdpReceiver
from edge_node.control_state.state_manager import ControllerMode, ControllerStateManager
from edge_node.fusion.fuser import fuse_modalities
from edge_node.motion_inference.predictor import OneEuroFilter, TFLiteMotionPredictor
from edge_node.preprocessing.calibration import NeutralCalibrator
from edge_node.receiver.udp_receiver import MotionUdpReceiver
from edge_node.vision_inference.stub import VisionState
from iot_device.sensor_client.acquisition import load_phyphox_csv
from iot_device.sensor_client.sender import MotionUdpSender
from shared.config import PROJECT_ROOT, WINDOW_SAMPLES
from shared.messages import ControlStateMessage

REAL_DIR = PROJECT_ROOT / "ml" / "datasets" / "raw" / "real"


class TestEdgeAndDestination(unittest.TestCase):
    def test_one_euro_filter_smooths_noise_and_tracks_step(self) -> None:
        f = OneEuroFilter(min_cutoff=1.8, beta=2.5)
        rng = np.random.default_rng(0)
        noisy = np.concatenate([np.zeros(50), np.ones(50)]) + rng.normal(0, 0.05, 100)
        out = [f.filter(float(v), i * 0.02) for i, v in enumerate(noisy)]
        self.assertLess(float(np.std(out[10:45])), float(np.std(noisy[10:45])))
        self.assertGreater(float(np.mean(out[-15:])), 0.90)

    def test_state_manager_activation_and_stale_safety(self) -> None:
        sm = ControllerStateManager(auto_activate=False, stale_timeout_s=0.5)
        self.assertEqual(sm.mode, ControllerMode.CALIBRATING)

        msg = sm.step(1.0, motion_age_s=0.01, has_full_window=True, is_calibrated=True, steering=0.8)
        self.assertFalse(msg.controller_active)
        self.assertEqual(msg.steering, 0.0)
        self.assertEqual(sm.mode, ControllerMode.INACTIVE)

        # Activate via OPEN_PALM
        msg = fuse_modalities(
            sm, 1.1, 0.01, True, True, steering=-0.6, longitudinal=0.5,
            vision=VisionState(gesture="OPEN_PALM", confidence=0.95),
        )
        self.assertTrue(msg.controller_active)
        self.assertAlmostEqual(msg.steering, -0.6)
        self.assertAlmostEqual(msg.longitudinal, 0.5)

        # Stale motion forces emergency neutral
        msg = sm.step(2.0, motion_age_s=0.8, has_full_window=True, is_calibrated=True, steering=-0.6)
        self.assertFalse(msg.controller_active)
        self.assertEqual(msg.steering, 0.0)
        self.assertEqual(msg.reason, "stale_motion")
        self.assertEqual(sm.mode, ControllerMode.EMERGENCY_NEUTRAL)

    def test_mapper_simultaneous_keys_proportional_and_release(self) -> None:
        backend = MockKeyBackend()
        mapper = GameControlMapper(
            backend,
            config=MapperConfig(steer_deadzone=0.1, long_deadzone=0.2, proportional_steering=True),
        )

        # Full left + brake -> A and S held simultaneously
        state = ControlStateMessage(1, 1.0, True, steering=-1.0, longitudinal=-0.9, nitro=True)
        held = mapper.apply(state, is_stale=False, now=0.01)
        self.assertEqual(held, {"A", "S", "SPACE"})
        self.assertEqual(backend.held, {"A", "S", "SPACE"})

        # Sustained nitro=True must NOT keep holding SPACE on next tick
        held2 = mapper.apply(state, is_stale=False, now=0.02)
        self.assertEqual(held2, {"A", "S"})

        # Drift is not a camera/game action anymore; it is handled through motion.
        # A legacy drift=True flag must not alias to the brake key or press anything.
        drift_state = ControlStateMessage(2, 1.05, True, steering=0.0, longitudinal=0.0, drift=True)
        self.assertEqual(mapper.apply(drift_state, is_stale=False, now=0.03), set())
        self.assertEqual(mapper.apply(drift_state, is_stale=False, now=0.04), set())

        # Return to neutral first, then verify instant-start variable press duration at -0.4 steering
        mapper.apply(ControlStateMessage(2, 0.5, True, steering=0.0, longitudinal=0.8), is_stale=False, now=0.5)
        mid_state = ControlStateMessage(3, 1.1, True, steering=-0.4, longitudinal=0.8)
        a_ticks = 0
        for k in range(20):
            held_k = mapper.apply(mid_state, is_stale=False, now=1.0 + k * 0.01)
            if k == 0:
                self.assertIn("A", held_k)
            self.assertIn("W", held_k)
            self.assertNotIn("D", held_k)
            if "A" in held_k:
                a_ticks += 1
        self.assertGreater(a_ticks, 4)
        self.assertLess(a_ticks, 16)

        # Instant counter-steer reversal: flipping to +0.95 immediately holds D with zero A lag
        rev_state = ControlStateMessage(3, 1.3, True, steering=0.95, longitudinal=0.8)
        held_rev = mapper.apply(rev_state, is_stale=False, now=1.25)
        self.assertEqual(held_rev, {"D", "W"})

        # Variable press duration: larger angle produces longer continuous press than small angle
        small_mapper = GameControlMapper(MockKeyBackend())
        large_mapper = GameControlMapper(MockKeyBackend())
        small_state = ControlStateMessage(4, 1.4, True, steering=-0.10, longitudinal=0.0)
        large_state = ControlStateMessage(5, 1.4, True, steering=-0.60, longitudinal=0.0)
        small_seq = ["A" in small_mapper.apply(small_state, is_stale=False, now=2.0 + k * 0.01) for k in range(10)]
        large_seq = ["A" in large_mapper.apply(large_state, is_stale=False, now=2.0 + k * 0.01) for k in range(10)]
        self.assertTrue(small_seq[0])
        self.assertGreaterEqual(sum(small_seq), 2)
        self.assertGreater(sum(large_seq), sum(small_seq))

        # Instant cancel on return to neutral mid-press
        self.assertEqual(large_mapper.apply(ControlStateMessage(6, 1.5, True, steering=0.0, longitudinal=0.0), is_stale=False, now=2.11), set())

        # Stale state releases all keys immediately
        held_stale = mapper.apply(mid_state, is_stale=True, now=1.30)
        self.assertEqual(held_stale, set())
        self.assertEqual(backend.held, set())

    def test_end_to_end_udp_pipeline_with_real_phyphox_clips(self) -> None:
        edge_rx = MotionUdpReceiver("127.0.0.1", 0)
        dest_rx = ControlUdpReceiver("127.0.0.1", 0, stale_timeout_s=0.3)
        edge_rx.start()
        dest_rx.start()

        predictor = TFLiteMotionPredictor()
        calibrator = NeutralCalibrator()
        sm = ControllerStateManager(auto_activate=True, stale_timeout_s=0.5)
        backend = MockKeyBackend()
        mapper = GameControlMapper(
            backend,
            config=MapperConfig(steer_deadzone=0.15, long_deadzone=0.25, proportional_steering=False),
        )

        try:
            csv_files = sorted(REAL_DIR.glob("*.csv"))
            neu_samples = load_phyphox_csv(next(f for f in csv_files if f.name.startswith("neutral_")))

            with MotionUdpSender("127.0.0.1", edge_rx.bound_port) as iot_tx:
                import socket
                ctrl_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                try:
                    for i in range(0, len(neu_samples), 25):
                        iot_tx.send_samples(neu_samples[i : i + 25])
                        time.sleep(0.002)
                    time.sleep(0.05)

                    snaps, age = edge_rx.snapshot(200)
                    self.assertLess(age, 0.5)
                    calibrator.fit(np.asarray([s.as_vector() for s in snaps[-150:]], dtype=np.float32))
                    sm.on_calibration_complete()

                    def run_clip_through_pipeline(prefix: str) -> set[str]:
                        predictor.reset_filters()
                        clip = load_phyphox_csv(next(f for f in csv_files if f.name.startswith(prefix)))
                        for i in range(0, len(clip), 25):
                            iot_tx.send_samples(clip[i : i + 25])
                            time.sleep(0.002)
                        time.sleep(0.05)
                        win_samples, clip_age = edge_rx.snapshot(WINDOW_SAMPLES)
                        cal_win = calibrator.transform(
                            np.asarray([s.as_vector() for s in win_samples], dtype=np.float32)
                        )
                        steer, long = predictor.predict_smooth(cal_win, timestamp=time.monotonic())
                        ctrl_msg = sm.step(time.time(), clip_age, True, True, steer, long)
                        ctrl_sock.sendto(ctrl_msg.to_json().encode("utf-8"), ("127.0.0.1", dest_rx.bound_port))
                        time.sleep(0.03)
                        latest, is_stale = dest_rx.current_state()
                        return mapper.apply(latest, is_stale=is_stale, now=time.monotonic())

                    self.assertEqual(run_clip_through_pipeline("neutral_"), set())
                    self.assertEqual(run_clip_through_pipeline("steer_left_hold_"), {"A"})
                    self.assertEqual(run_clip_through_pipeline("steer_right_hold_"), {"D"})
                    self.assertEqual(run_clip_through_pipeline("left_pull_"), {"A", "S"})
                    self.assertEqual(run_clip_through_pipeline("right_pull_"), {"D", "S"})

                    time.sleep(0.35)
                    latest, is_stale = dest_rx.current_state()
                    self.assertTrue(is_stale)
                    self.assertEqual(mapper.apply(latest, is_stale=is_stale, now=time.monotonic()), set())
                    self.assertEqual(backend.held, set())
                finally:
                    ctrl_sock.close()
        finally:
            edge_rx.stop()
            dest_rx.stop()


if __name__ == "__main__":
    unittest.main()
