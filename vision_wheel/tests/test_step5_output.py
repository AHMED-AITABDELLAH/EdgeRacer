"""Unit tests for Step 5: game mapper, double-tap SPIN macro, nitro pulse, HUD, and CLI args."""

from __future__ import annotations

import unittest

import numpy as np

from destination.game_controller.keyboard_backend import MockKeyBackend
from vision_wheel.engine.gesture_state import WheelControlState
from vision_wheel.engine.pipeline import PipelineFrameOutput
from vision_wheel.messages import TwoHandFrameMessage
from vision_wheel.output.dashboard import render_dashboard
from vision_wheel.output.game_mapper import VisionWheelGameMapper
from vision_wheel.run_vision_wheel import parse_args
from vision_wheel.tracking.cross_spin import CrossSpinStatus
from vision_wheel.tracking.virtual_imu import SteeringFrameResult
from vision_wheel.tracking.wheel_tracker import WheelState


def _state(
    ts: float,
    active: bool = True,
    steering: float = 0.0,
    accel: bool = False,
    brake: bool = False,
    nitro: bool = False,
    spin: bool = False,
    reason: str = "ok",
) -> WheelControlState:
    return WheelControlState(
        timestamp=ts,
        controller_active=active,
        steering=steering,
        accel=accel,
        brake=brake,
        nitro=nitro,
        spin=spin,
        reason=reason,
    )


class TestStep5OutputAndCLI(unittest.TestCase):
    def test_wasd_simultaneous_steer_accel_and_release_on_inactive(self) -> None:
        backend = MockKeyBackend()
        mapper = VisionWheelGameMapper(backend=backend, arrows=False)

        held = mapper.apply(_state(0.0, active=True, steering=1.0, accel=True), now=0.0)
        self.assertEqual(held, {"W", "D"})
        self.assertEqual(backend.held, {"W", "D"})

        # Brake overrides accel while steering left
        held = mapper.apply(_state(0.05, active=True, steering=-1.0, brake=True), now=0.05)
        self.assertEqual(held, {"S", "A"})
        self.assertEqual(backend.held, {"S", "A"})

        # Inactive immediately releases all keys
        held = mapper.apply(_state(0.10, active=False, steering=-1.0, brake=True), now=0.10)
        self.assertEqual(held, set())
        self.assertEqual(backend.held, set())

    def test_arrow_bindings_and_nitro_pulse(self) -> None:
        backend = MockKeyBackend()
        mapper = VisionWheelGameMapper(backend=backend, arrows=True, nitro_pulse_s=0.08)

        # Nitro triggers SPACE pulse while holding UP
        held0 = mapper.apply(_state(0.0, active=True, accel=True, nitro=True), now=0.0)
        self.assertEqual(held0, {"UP", "SPACE"})

        # Still pulsing at 0.05s
        held1 = mapper.apply(_state(0.05, active=True, accel=True, nitro=False), now=0.05)
        self.assertEqual(held1, {"UP", "SPACE"})

        # Released after 0.08s
        held2 = mapper.apply(_state(0.10, active=True, accel=True, nitro=False), now=0.10)
        self.assertEqual(held2, {"UP"})

    def test_non_blocking_double_tap_spin_macro(self) -> None:
        backend = MockKeyBackend()
        mapper = VisionWheelGameMapper(
            backend=backend,
            arrows=False,
            spin_tap_s=0.06,
            spin_gap_s=0.08,
        )
        # Trigger spin at t=0.0 -> tap1 [0.00, 0.06), gap [0.06, 0.14), tap2 [0.14, 0.20)
        self.assertIn("S", mapper.apply(_state(0.00, active=True, spin=True), now=0.00))
        self.assertIn("S", mapper.apply(_state(0.04, active=True), now=0.04))
        self.assertNotIn("S", mapper.apply(_state(0.08, active=True), now=0.08))
        self.assertNotIn("S", mapper.apply(_state(0.12, active=True), now=0.12))
        self.assertIn("S", mapper.apply(_state(0.16, active=True), now=0.16))
        self.assertNotIn("S", mapper.apply(_state(0.22, active=True), now=0.22))

    def test_dashboard_renders_cleanly(self) -> None:
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        msg = TwoHandFrameMessage(
            device_id="test",
            sequence=1,
            timestamp=1.0,
            source="synthetic",
            hands=(),
        )
        wheel = WheelState(
            timestamp=1.0,
            num_hands=0,
            left_hand=None,
            right_hand=None,
            raw_angle_rad=None,
            angle_rad=0.0,
            normalized_steering=0.25,
            wrist_dx=None,
            status="idle",
            dropout_s=0.0,
        )
        steer_res = SteeringFrameResult(
            wheel=wheel,
            imu_samples_generated=0,
            last_imu=np.array([0, 0, 0, 9.81, 0, 0], dtype=np.float32),
            raw_cnn_steering=0.2,
            raw_cnn_longitudinal=0.0,
            raw_cnn_velocity=0.0,
            smooth_steering=0.22,
            smooth_longitudinal=0.0,
            cnn_latency_ms=0.02,
        )
        out = PipelineFrameOutput(
            steering=steer_res,
            left_pose="FIST",
            left_conf=0.99,
            right_pose="INDEX_ACCEL",
            right_conf=0.95,
            cross=CrossSpinStatus(crossed=False, triggered=False, wrist_dx=None, armed=True),
            control=_state(1.0, active=True, steering=0.22, accel=True, reason="index_accel"),
            pose_latency_ms=0.02,
        )
        vis = render_dashboard(bgr, msg, out, held_keys={"W", "D"}, fps=30.0, dry_run=True)
        self.assertEqual(vis.shape, bgr.shape)
        self.assertEqual(vis.dtype, np.uint8)

    def test_cli_arg_parsing(self) -> None:
        args = parse_args(["--source", "webcam", "--dry-run", "--arrows", "--max-steer-deg", "28"])
        self.assertEqual(args.source, "webcam")
        self.assertTrue(args.dry_run)
        self.assertTrue(args.arrows)
        self.assertAlmostEqual(args.max_steer_deg, 28.0)


if __name__ == "__main__":
    unittest.main()
