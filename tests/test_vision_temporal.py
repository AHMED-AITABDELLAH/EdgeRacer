"""Step 7.4 tests: temporal debouncer, priority deactivation, one-shot events, and SWIRL trajectory."""

from __future__ import annotations

import unittest

import numpy as np

from edge_node.control_state.state_manager import ControllerMode, ControllerStateManager
from edge_node.fusion.fuser import fuse_modalities
from edge_node.vision_inference.gesture_engine import VisionEngineConfig, VisionGestureEngine
from edge_node.vision_inference.stub import VisionState
from edge_node.vision_inference.swirl import SwirlTrajectoryRecognizer
from ml.data_generation.vision_simulator import (
    generate_continuous_vision_session,
    generate_static_session,
)


class TestVisionTemporal(unittest.TestCase):
    def test_short_accidental_pose_rejected_and_held_pose_fires_once(self) -> None:
        engine = VisionGestureEngine(config=VisionEngineConfig(nitro_cooldown_s=0.5))
        t = 100.0

        # 2 accidental THUMBS_UP frames surrounded by NONE must NOT fire
        for g in ("NONE", "NONE", "THUMBS_UP", "THUMBS_UP", "NONE", "NONE"):
            t += 0.033
            probs = {"NONE": 0.95} if g == "NONE" else {"THUMBS_UP": 0.95}
            dec = engine.process_probabilities(probs, hand_present=True, timestamp=t, controller_active=True)
            self.assertFalse(dec.nitro_event)

        # Held THUMBS_UP for 10 frames fires strictly ONCE
        nitro_fires = 0
        for _ in range(10):
            t += 0.033
            dec = engine.process_probabilities({"THUMBS_UP": 0.96}, hand_present=True, timestamp=t, controller_active=True)
            if dec.nitro_event:
                nitro_fires += 1
        self.assertEqual(nitro_fires, 1)

        # Must return to NONE and wait cooldown before re-arming
        for _ in range(4):
            t += 0.20
            dec = engine.process_probabilities({"NONE": 0.96}, hand_present=True, timestamp=t, controller_active=True)
            self.assertFalse(dec.nitro_event)

        nitro_fires_2 = 0
        for _ in range(6):
            t += 0.033
            dec = engine.process_probabilities({"THUMBS_UP": 0.96}, hand_present=True, timestamp=t, controller_active=True)
            if dec.nitro_event:
                nitro_fires_2 += 1
        self.assertEqual(nitro_fires_2, 1)

    def test_peace_sign_is_not_a_drift_action_and_pointing_up_deactivates(self) -> None:
        engine = VisionGestureEngine()
        t = 200.0

        # PEACE_SIGN may still be classified as a pose, but must never emit Drift:
        # Drift is controlled through motion, not a camera gesture.
        saw_peace_pose = False
        for _ in range(8):
            t += 0.033
            dec = engine.process_probabilities(
                {"PEACE_SIGN": 0.95}, hand_present=True, timestamp=t, controller_active=True
            )
            saw_peace_pose = saw_peace_pose or dec.debounced_gesture == "PEACE_SIGN"
            self.assertFalse(dec.drift_event)
        self.assertTrue(saw_peace_pose)

        # Returning to / repeating the pose still never creates a Drift action.
        for gesture in ("NONE", "PEACE_SIGN", "PEACE_SIGN", "PEACE_SIGN", "PEACE_SIGN"):
            t += 0.033
            dec = engine.process_probabilities(
                {gesture: 0.95}, hand_present=True, timestamp=t, controller_active=True
            )
            self.assertFalse(dec.drift_event)

        # POINTING_UP (index finger raised) wins within 2 frames and deactivates.
        deactivated = False
        for _ in range(2):
            t += 0.033
            dec = engine.process_probabilities(
                {"POINTING_UP": 0.95}, hand_present=True, timestamp=t, controller_active=True
            )
            if dec.deactivate_event:
                deactivated = True
                self.assertEqual(dec.debounced_gesture, "POINTING_UP")
        self.assertTrue(deactivated)

    def test_swirl_accepts_full_cw_ccw_and_rejects_partial_and_steering_sway(self) -> None:
        rec = SwirlTrajectoryRecognizer()
        t = 10.0

        # 1. Horizontal steering sway must NOT trigger SWIRL
        for k in range(30):
            t += 0.033
            x = 0.5 + 0.15 * np.sin(2.0 * np.pi * k / 20.0)
            y = 0.6 + 0.01 * np.cos(2.0 * np.pi * k / 20.0)
            self.assertIsNone(rec.update(t, True, float(x), float(y), palm_scale=0.12, handedness="Right"))

        # 2. Partial 150-degree arc must NOT trigger SWIRL
        rec.reset()
        for k in range(20):
            t += 0.033
            ang = np.deg2rad(150.0) * (k / 19.0)
            x = 0.5 + 0.12 * np.cos(ang)
            y = 0.6 + 0.12 * np.sin(ang)
            self.assertIsNone(rec.update(t, True, float(x), float(y), palm_scale=0.12, handedness="Right"))

        # 3. Full CW circle fires strictly ONCE
        rec.reset()
        cw_events = []
        for k in range(28):
            t += 0.033
            ang = 2.0 * np.pi * 1.10 * (k / 27.0)
            x = 0.5 + 0.12 * np.cos(ang)
            y = 0.6 + 0.12 * np.sin(ang)
            ev = rec.update(t, True, float(x), float(y), palm_scale=0.12, handedness="Right")
            if ev is not None:
                cw_events.append(ev)
        self.assertEqual(len(cw_events), 1)
        self.assertEqual(cw_events[0].direction, "CW")
        self.assertGreater(cw_events[0].confidence, 0.75)

        # 4. Full CCW circle after cooldown fires strictly ONCE
        t += 1.5
        ccw_events = []
        for k in range(28):
            t += 0.033
            ang = -2.0 * np.pi * 1.10 * (k / 27.0)
            x = 0.5 + 0.12 * np.cos(ang)
            y = 0.6 + 0.12 * np.sin(ang)
            ev = rec.update(t, True, float(x), float(y), palm_scale=0.12, handedness="Right")
            if ev is not None:
                ccw_events.append(ev)
        self.assertEqual(len(ccw_events), 1)
        self.assertEqual(ccw_events[0].direction, "CCW")

    def test_continuous_synthetic_session_and_require_vision_failsafe(self) -> None:
        engine = VisionGestureEngine()
        sm = ControllerStateManager(require_vision=True, stale_timeout_s=0.5)
        sm.on_calibration_complete()
        self.assertEqual(sm.mode, ControllerMode.INACTIVE)

        session = generate_continuous_vision_session(seed=123, fps=30.0)
        activated = False
        nitro_count = 0
        peace_sign_count = 0
        swirl_count = 0
        deactivated_at_end = False

        for frame, _gt in session:
            dec = engine.process_landmark_frame(frame, controller_active=(sm.mode == ControllerMode.ACTIVE))
            vs = VisionState(
                gesture=dec.debounced_gesture,
                confidence=dec.confidence,
                timestamp=frame.timestamp,
                hand_present=dec.hand_present,
                vision_status=dec.vision_status,
                activate_event=dec.activate_event,
                deactivate_event=dec.deactivate_event,
                nitro_event=dec.nitro_event,
                drift_event=dec.drift_event,
                swirl_event=dec.swirl_event,
                probs=dec.probs,
                use_edge_events=True,
            )
            ctrl = fuse_modalities(
                sm,
                timestamp=frame.timestamp,
                motion_age_s=0.01,
                has_full_window=True,
                is_calibrated=True,
                steering=-0.5,
                longitudinal=0.7,
                vision=vs,
                vision_stale=False,
            )
            if ctrl.controller_active:
                activated = True
            if ctrl.nitro:
                nitro_count += 1
            # PEACE_SIGN is still recognized as a vision pose, but no longer maps
            # to Drift because that action is controlled through phone motion.
            if dec.debounced_gesture == "PEACE_SIGN":
                peace_sign_count += 1
            self.assertFalse(ctrl.drift)
            if dec.swirl_event is not None:
                swirl_count += 1
                # SWIRL must NOT trigger nitro or drift
                self.assertFalse(ctrl.nitro)
                self.assertFalse(ctrl.drift)
            if dec.deactivate_event:
                deactivated_at_end = True
                self.assertFalse(ctrl.controller_active)
                self.assertEqual(ctrl.steering, 0.0)

        self.assertTrue(activated)
        self.assertEqual(nitro_count, 1)
        self.assertGreater(peace_sign_count, 0)
        self.assertEqual(swirl_count, 1)
        self.assertTrue(deactivated_at_end)

        # Verify require_vision stale fail-safe forces neutral and requires fresh OPEN_PALM
        # Fail-safe reactivation also follows the right-hand-only policy.
        open_frames = generate_static_session(
            1, "OPEN_PALM", n_frames=6, seed=55, handedness="Right"
        )
        for f, _ in open_frames:
            dec = engine.process_landmark_frame(f, controller_active=(sm.mode == ControllerMode.ACTIVE))
            vs = VisionState(
                gesture=dec.debounced_gesture,
                confidence=dec.confidence,
                activate_event=dec.activate_event,
                deactivate_event=dec.deactivate_event,
                use_edge_events=True,
            )
            fuse_modalities(sm, f.timestamp, 0.01, True, True, 0.4, 0.5, vision=vs, vision_stale=False)
        self.assertEqual(sm.mode, ControllerMode.ACTIVE)

        stale_ctrl = fuse_modalities(sm, 9999.0, 0.01, True, True, 0.4, 0.5, vision=None, vision_stale=True)
        self.assertFalse(stale_ctrl.controller_active)
        self.assertEqual(stale_ctrl.reason, "stale_vision")
        self.assertEqual(sm.mode, ControllerMode.EMERGENCY_NEUTRAL)

    def test_open_palm_during_calibration_activates_once_calibrated(self) -> None:
        sm = ControllerStateManager(require_vision=True)
        self.assertEqual(sm.mode, ControllerMode.CALIBRATING)
        # OPEN_PALM arrives while motion is still calibrating
        c1 = fuse_modalities(
            sm, 1.0, 0.01, False, False, 0.0, 0.0,
            vision=VisionState(gesture="OPEN_PALM", confidence=0.95, activate_event=True, use_edge_events=True),
        )
        self.assertFalse(c1.controller_active)
        self.assertEqual(c1.reason, "calibrating")
        # Once calibration completes, pending activation transitions cleanly to ACTIVE
        sm.on_calibration_complete()
        self.assertEqual(sm.mode, ControllerMode.ACTIVE)
        c2 = sm.step(1.1, 0.01, True, True, steering=-0.3, longitudinal=0.4)
        self.assertTrue(c2.controller_active)
        self.assertAlmostEqual(c2.steering, -0.3)


if __name__ == "__main__":
    unittest.main()
