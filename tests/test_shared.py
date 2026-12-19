"""Unit tests for shared message contracts and validation."""

from __future__ import annotations

import math
import unittest

from shared.messages import (
    ControlStateMessage,
    HandLandmarkFrameMessage,
    MotionBatchMessage,
    MotionSample,
    VisionEventMessage,
)


class TestSharedMessages(unittest.TestCase):
    def test_motion_batch_roundtrip(self) -> None:
        msg = MotionBatchMessage(
            device_id="motion-phone",
            sequence=10,
            timestamp=1000.5,
            samples=(
                MotionSample(
                    t=0.01,
                    gyro_x=0.1,
                    gyro_y=-0.2,
                    gyro_z=0.3,
                    accel_x=9.4,
                    accel_y=0.5,
                    accel_z=-2.1,
                ),
            ),
        )
        decoded = MotionBatchMessage.from_json(msg.to_json())
        self.assertEqual(decoded, msg)
        self.assertEqual(decoded.samples[0].as_vector(), (0.1, -0.2, 0.3, 9.4, 0.5, -2.1))

    def test_motion_batch_rejects_nan_and_empty(self) -> None:
        with self.assertRaises(ValueError):
            MotionSample(0.0, math.nan, 0.0, 0.0, 0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            MotionBatchMessage(device_id="p1", sequence=0, timestamp=1.0, samples=())
        with self.assertRaises(ValueError):
            MotionBatchMessage.from_json('{"device_id":"p1","sequence":-1,"timestamp":1.0,"samples":[]}')

    def test_hand_landmark_frame_roundtrip_and_validation(self) -> None:
        pts = tuple((0.1 + i * 0.01, 0.2 + i * 0.01, 0.0) for i in range(21))
        msg = HandLandmarkFrameMessage(
            device_id="cam-webcam",
            sequence=5,
            timestamp=2000.5,
            source="webcam",
            hand_present=True,
            handedness="Right",
            detector_confidence=0.95,
            landmarks=pts,
        )
        decoded = HandLandmarkFrameMessage.from_json(msg.to_json())
        self.assertEqual(decoded.device_id, msg.device_id)
        self.assertEqual(decoded.sequence, msg.sequence)
        self.assertEqual(decoded.source, "webcam")
        self.assertTrue(decoded.hand_present)
        self.assertEqual(len(decoded.landmarks), 21)

        no_hand = HandLandmarkFrameMessage(
            device_id="cam-webcam",
            sequence=6,
            timestamp=2000.6,
            source="phone-web",
            hand_present=False,
            handedness="Unknown",
            detector_confidence=0.0,
            landmarks=(),
        )
        self.assertEqual(HandLandmarkFrameMessage.from_json(no_hand.to_json()), no_hand)

        # Reject wrong landmark count, NaN/Inf, invalid source, non-empty landmarks when hand_present=False
        with self.assertRaises(ValueError):
            HandLandmarkFrameMessage("cam", 1, 1.0, "webcam", True, "Right", 0.9, pts[:20])
        with self.assertRaises(ValueError):
            bad_pts = ((math.nan, 0.0, 0.0),) + pts[1:]
            HandLandmarkFrameMessage("cam", 1, 1.0, "webcam", True, "Right", 0.9, bad_pts)
        with self.assertRaises(ValueError):
            HandLandmarkFrameMessage("cam", 1, 1.0, "invalid-src", False)
        with self.assertRaises(ValueError):
            HandLandmarkFrameMessage("cam", 1, 1.0, "webcam", False, "Unknown", 0.0, pts)

    def test_vision_event_roundtrip_and_validation(self) -> None:
        msg = VisionEventMessage(
            device_id="cam-phone",
            sequence=3,
            timestamp=2000.25,
            gesture="OPEN_PALM",
            confidence=0.92,
            player_present=True,
        )
        decoded = VisionEventMessage.from_json(msg.to_json())
        self.assertEqual(decoded, msg)

        swirl = VisionEventMessage(
            device_id="cam-phone",
            sequence=4,
            timestamp=2001.0,
            gesture="SWIRL",
            confidence=0.88,
            player_present=True,
            event_id="swirl-1",
            direction="CW",
        )
        self.assertEqual(VisionEventMessage.from_json(swirl.to_json()), swirl)

        with self.assertRaises(ValueError):
            VisionEventMessage("cam", 1, 1.0, "INVALID_GESTURE", 0.9)
        with self.assertRaises(ValueError):
            VisionEventMessage("cam", 1, 1.0, "OPEN_PALM", 1.5)

    def test_control_state_roundtrip_and_neutral(self) -> None:
        msg = ControlStateMessage(
            sequence=7,
            timestamp=3000.1,
            controller_active=True,
            steering=-0.75,
            longitudinal=0.5,
            nitro=True,
            drift=False,
            reason="ok",
        )
        decoded = ControlStateMessage.from_json(msg.to_json())
        self.assertEqual(decoded, msg)

        neutral = ControlStateMessage.neutral(sequence=8, timestamp=3000.2, reason="stale_motion")
        self.assertFalse(neutral.controller_active)
        self.assertEqual(neutral.steering, 0.0)
        self.assertEqual(neutral.longitudinal, 0.0)
        self.assertFalse(neutral.nitro)
        self.assertFalse(neutral.drift)

        with self.assertRaises(ValueError):
            ControlStateMessage(1, 1.0, True, -1.2, 0.0)
        with self.assertRaises(ValueError):
            ControlStateMessage(1, 1.0, True, 0.0, 1.1)


if __name__ == "__main__":
    unittest.main()
