"""Unit tests + real-clip replay verification for Step 4 (CrossSpin + TwoHandStateMachine)."""

from __future__ import annotations

import unittest

from vision_wheel.capture.two_hand_source import load_two_hand_csv
from vision_wheel.config import RAW_RECORDINGS_DIR
from vision_wheel.engine.gesture_state import TwoHandGestureStateMachine
from vision_wheel.engine.pipeline import VisionWheelPipeline
from vision_wheel.tracking.cross_spin import CrossSpinDetector


class TestStep4CrossSpinAndStateMachine(unittest.TestCase):
    def test_cross_spin_edge_trigger_and_uncross_rearm(self) -> None:
        det = CrossSpinDetector(
            cross_dx_threshold=0.22,
            uncross_dx_threshold=0.30,
            confirm_frames=2,
            uncross_confirm_frames=3,
            cooldown_s=0.50,
        )
        # Normal wheel distance -> not crossed
        s0 = det.update(0.00, 0.45, 2)
        self.assertFalse(s0.crossed)
        self.assertFalse(s0.triggered)
        self.assertTrue(s0.armed)

        # Frame 1 crossed -> confirming, not yet triggered
        s1 = det.update(0.03, 0.16, 2)
        self.assertFalse(s1.triggered)

        # Frame 2 crossed -> triggers ONCE
        s2 = det.update(0.06, 0.15, 2)
        self.assertTrue(s2.crossed)
        self.assertTrue(s2.triggered)
        self.assertFalse(s2.armed)

        # Holding crossed -> must NOT re-trigger
        s3 = det.update(0.80, 0.14, 2)
        self.assertTrue(s3.crossed)
        self.assertFalse(s3.triggered)

        # Inside hysteresis deadband (0.25) -> stays disarmed
        for i in range(4):
            sd = det.update(0.90 + 0.03 * i, 0.25, 2)
            self.assertFalse(sd.armed)

        # Uncross >= 0.30 for 3 frames -> re-arms
        det.update(1.10, 0.42, 2)
        det.update(1.13, 0.43, 2)
        su = det.update(1.16, 0.44, 2)
        self.assertFalse(su.crossed)
        self.assertTrue(su.armed)

        # Second cross triggers again
        det.update(1.20, 0.15, 2)
        s_second = det.update(1.23, 0.14, 2)
        self.assertTrue(s_second.triggered)

    def test_activate_requires_right_hand_only_thumbs_up(self) -> None:
        sm = TwoHandGestureStateMachine(activate_frames=3, deactivate_frames=2)

        # BOTH hands thumbs up while INACTIVE must NOT activate
        for i in range(5):
            st = sm.update(i * 0.03, 0.0, "THUMBS_UP", 0.99, "THUMBS_UP", 0.99)
            self.assertFalse(st.controller_active)

        # RIGHT hand ONLY thumbs up activates after 3 frames
        for i in range(5, 8):
            st = sm.update(i * 0.03, 0.2, None, 0.0, "THUMBS_UP", 0.99)
        self.assertTrue(st.controller_active)
        self.assertEqual(st.reason, "activate_thumbs_up_right")

    def test_deactivate_priority_releases_everything(self) -> None:
        sm = TwoHandGestureStateMachine(activate_frames=1, deactivate_frames=2, pedal_frames=1)
        sm.update(0.0, 0.0, None, 0.0, "THUMBS_UP", 0.99)
        self.assertTrue(sm.active)

        # Accel + steer active
        st_acc = sm.update(0.03, 0.7, "INDEX_ACCEL", 0.99, "INDEX_ACCEL", 0.99)
        self.assertTrue(st_acc.accel)
        self.assertAlmostEqual(st_acc.steering, 0.7)

        # Right hand THUMBS_DOWN deactivates and clears all flags
        sm.update(0.06, 0.7, "INDEX_ACCEL", 0.99, "THUMBS_DOWN", 0.99)
        st_off = sm.update(0.09, 0.7, "INDEX_ACCEL", 0.99, "THUMBS_DOWN", 0.99)
        self.assertFalse(st_off.controller_active)
        self.assertEqual(st_off.steering, 0.0)
        self.assertFalse(st_off.accel)
        self.assertFalse(st_off.brake)
        self.assertFalse(st_off.nitro)
        self.assertFalse(st_off.spin)
        self.assertEqual(st_off.reason, "deactivate_thumbs_down")

    def test_both_hand_rules_for_accel_brake_and_nitro(self) -> None:
        sm = TwoHandGestureStateMachine(
            activate_frames=1,
            pedal_frames=2,
            pedal_release_frames=2,
            nitro_frames=2,
            nitro_cooldown_s=1.0,
        )
        sm.update(0.0, 0.0, None, 0.0, "THUMBS_UP", 0.99)
        # Release thumbs up so nitro re-arms
        sm.update(0.03, 0.0, "FIST", 0.99, "FIST", 0.99)

        # Single hand INDEX_ACCEL must NOT accelerate
        for i in range(4):
            st = sm.update(0.06 + i * 0.03, -0.4, "FIST", 0.99, "INDEX_ACCEL", 0.99)
            self.assertFalse(st.accel)

        # BOTH hands INDEX_ACCEL accelerates while keeping steering
        sm.update(0.20, -0.4, "INDEX_ACCEL", 0.99, "INDEX_ACCEL", 0.99)
        st_acc = sm.update(0.23, -0.4, "INDEX_ACCEL", 0.99, "INDEX_ACCEL", 0.99)
        self.assertTrue(st_acc.accel)
        self.assertFalse(st_acc.brake)
        self.assertAlmostEqual(st_acc.steering, -0.4)

        # BOTH hands PINKY_BRAKE overrides accel while keeping steering
        sm.update(0.26, 0.5, "PINKY_BRAKE", 0.99, "PINKY_BRAKE", 0.99)
        st_brk = sm.update(0.29, 0.5, "PINKY_BRAKE", 0.99, "PINKY_BRAKE", 0.99)
        self.assertTrue(st_brk.brake)
        self.assertFalse(st_brk.accel)
        self.assertAlmostEqual(st_brk.steering, 0.5)

        # Single hand THUMBS_UP while active must NOT fire nitro
        sm.update(0.32, 0.0, "FIST", 0.99, "THUMBS_UP", 0.99)
        st_no_nitro = sm.update(0.35, 0.0, "FIST", 0.99, "THUMBS_UP", 0.99)
        self.assertFalse(st_no_nitro.nitro)

        # BOTH hands THUMBS_UP fires nitro ONCE
        sm.update(0.40, 0.0, "THUMBS_UP", 0.99, "THUMBS_UP", 0.99)
        st_nitro = sm.update(0.43, 0.0, "THUMBS_UP", 0.99, "THUMBS_UP", 0.99)
        self.assertTrue(st_nitro.nitro)
        st_nitro_hold = sm.update(0.46, 0.0, "THUMBS_UP", 0.99, "THUMBS_UP", 0.99)
        self.assertFalse(st_nitro_hold.nitro)

    def test_end_to_end_pipeline_on_recorded_clips(self) -> None:
        pipe = VisionWheelPipeline()

        def _replay(folder: str, start_active: bool) -> list:
            pipe.reset()
            pipe.state_machine.active = start_active
            csv_path = sorted((RAW_RECORDINGS_DIR / folder).glob("*.csv"))[0]
            rows = load_two_hand_csv(csv_path)
            return [pipe.process_frame(msg).control for msg, _ in rows]

        # THUMBS_UP_RIGHT activates when inactive
        act_outs = _replay("thumbs_up_right", start_active=False)
        self.assertTrue(any(o.controller_active for o in act_outs))

        # THUMBS_DOWN_RIGHT deactivates when active
        deact_outs = _replay("thumbs_down_right", start_active=True)
        self.assertTrue(any(not o.controller_active for o in deact_outs))

        # INDEX_ACCEL triggers accel while active
        acc_outs = _replay("index_accel", start_active=True)
        self.assertGreater(sum(1 for o in acc_outs if o.accel), 100)

        # PINKY_BRAKE triggers brake while active
        brk_outs = _replay("pinky_brake", start_active=True)
        self.assertGreater(sum(1 for o in brk_outs if o.brake), 100)

        # THUMBS_UP_BOTH triggers nitro edge event(s) while active
        nit_outs = _replay("thumbs_up_both", start_active=True)
        self.assertGreaterEqual(sum(1 for o in nit_outs if o.nitro), 1)

        # CROSS_SPIN triggers spin edge event(s) while active, and FIST does not
        cross_outs = _replay("cross_spin", start_active=True)
        self.assertGreaterEqual(sum(1 for o in cross_outs if o.spin), 1)
        fist_outs = _replay("fist", start_active=True)
        self.assertEqual(sum(1 for o in fist_outs if o.spin), 0)


if __name__ == "__main__":
    unittest.main()
