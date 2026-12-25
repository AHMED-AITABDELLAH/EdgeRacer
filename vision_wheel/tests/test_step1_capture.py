"""Step 1 tests: two-hand messages, spatial slot assignment, capture, CSV roundtrip, recorder, and audit."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from vision_wheel.capture.record_gesture import (
    prompt_gesture_choice,
    record_gesture_clip,
    run_interactive_camera_recorder,
)
from vision_wheel.capture.two_hand_source import (
    TwoHandCaptureSource,
    assign_spatial_slots,
    compute_hand_metrics,
    compute_wheel_metrics,
    draw_two_hand_overlay,
    load_two_hand_csv,
    save_two_hand_csv,
)
from vision_wheel.capture.video_audit import summarize_audit_frames
from vision_wheel.messages import HandObservation, TwoHandFrameMessage


def _make_hand_lms(wrist_x: float, wrist_y: float, index_z: float = -0.15, pinky_ext: float = 0.0) -> tuple[tuple[float, float, float], ...]:
    pts = []
    for i in range(21):
        x = wrist_x + 0.01 * (i % 5 - 2)
        y = wrist_y - 0.02 * (i // 5)
        z = 0.0
        pts.append([x, y, z])
    pts[0] = [wrist_x, wrist_y, 0.0]
    pts[9] = [wrist_x, wrist_y - 0.10, 0.0]
    pts[5] = [wrist_x - 0.03, wrist_y - 0.09, 0.0]
    pts[8] = [wrist_x - 0.03, wrist_y - 0.14, index_z * 0.10]
    pts[17] = [wrist_x + 0.03, wrist_y - 0.06, 0.0]
    pts[20] = [wrist_x + 0.03, wrist_y - 0.06 - pinky_ext * 0.10, 0.0]
    return tuple((float(p[0]), float(p[1]), float(p[2])) for p in pts)


class _FakeCapture:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = list(frames)
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802
        return True

    def get(self, _prop: int) -> float:
        return 30.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._frames:
            return False, None
        return True, self._frames.pop(0)

    def release(self) -> None:
        self.released = True


class _FakeTwoHandExtractor:
    def __init__(self) -> None:
        self.closed = False
        self.last_rgb: np.ndarray | None = None
        self._left = _make_hand_lms(0.25, 0.65)
        self._right = _make_hand_lms(0.75, 0.60)

    def extract(self, rgb_frame: np.ndarray, timestamp_ms: int):
        self.last_rgb = rgb_frame.copy()
        # Deliberately return both labeled "Right" to verify spatial slot assignment ignores flipped labels
        return [
            ("Right", 0.92, self._right),
            ("Right", 0.90, self._left),
        ]

    def close(self) -> None:
        self.closed = True


class TestStep1Capture(unittest.TestCase):
    def test_two_hand_message_validation_and_roundtrip(self) -> None:
        h_l = HandObservation("left", "Left", 0.95, _make_hand_lms(0.25, 0.65))
        h_r = HandObservation("right", "Right", 0.93, _make_hand_lms(0.75, 0.60))
        msg = TwoHandFrameMessage("cam-0", 1, 100.5, "webcam", (h_l, h_r))
        decoded = TwoHandFrameMessage.from_json(msg.to_json())
        self.assertEqual(decoded.num_hands, 2)
        self.assertEqual(decoded.hands[0].slot, "left")
        self.assertEqual(decoded.hands[1].slot, "right")

        with self.assertRaises(ValueError):
            TwoHandFrameMessage("cam-0", 1, 100.5, "webcam", (h_l, h_r, h_l))
        bad_lms = list(_make_hand_lms(0.25, 0.65))
        bad_lms[0] = (math.nan, 0.5, 0.0)
        with self.assertRaises(ValueError):
            HandObservation("left", "Left", 0.9, tuple(bad_lms))

    def test_spatial_slot_assignment_and_wheel_metrics(self) -> None:
        raw = [
            ("Right", 0.9, _make_hand_lms(0.72, 0.60)),
            ("Right", 0.9, _make_hand_lms(0.28, 0.70)),
        ]
        hands = assign_spatial_slots(raw)
        self.assertEqual([h.slot for h in hands], ["left", "right"])
        wm = compute_wheel_metrics(hands)
        self.assertAlmostEqual(wm["dx"] or 0.0, 0.44, places=3)
        self.assertLess(wm["wheel_deg"] or 0.0, 0.0)

        # Single hand near previous right wrist keeps "right" slot
        single = assign_spatial_slots([("Left", 0.8, _make_hand_lms(0.70, 0.61))], (0.28, 0.70), (0.72, 0.60))
        self.assertEqual(single[0].slot, "right")

    def test_capture_source_mirror_overlay_and_csv_roundtrip(self) -> None:
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[:, :12, 0] = 255  # Blue stripe on left edge before mirror
        ext = _FakeTwoHandExtractor()
        cap = _FakeCapture([frame, frame])

        with TwoHandCaptureSource(mirror=True, capture=cap, extractor=ext) as src:
            item = src.read_frame()
            assert item is not None
            msg, bgr = item
            self.assertEqual(msg.num_hands, 2)
            self.assertEqual([h.slot for h in msg.hands], ["left", "right"])
            assert ext.last_rgb is not None
            self.assertEqual(int(ext.last_rgb[0, -1, 2]), 255)
            vis = draw_two_hand_overlay(bgr, msg, status_lines=("TEST",), footer_lines=("1:STEER",))
            self.assertEqual(vis.shape, bgr.shape)

            with tempfile.TemporaryDirectory() as tmp:
                csv_path = Path(tmp) / "steer.csv"
                save_two_hand_csv(csv_path, [(msg, "STEER")])
                loaded = load_two_hand_csv(str(csv_path))
                self.assertEqual(len(loaded), 1)
                self.assertEqual(loaded[0][1], "STEER")
                self.assertEqual(loaded[0][0].num_hands, 2)
                self.assertAlmostEqual(loaded[0][0].hands[0].wrist_xy[0], 0.25, places=4)

        self.assertTrue(cap.released)
        self.assertTrue(ext.closed)

    def test_prompt_and_record_gesture_clip(self) -> None:
        answers = iter(["99", "3"])
        self.assertEqual(prompt_gesture_choice(lambda _p: next(answers)), "INDEX_ACCEL")
        self.assertEqual(prompt_gesture_choice(lambda _p: "pinky_brake"), "PINKY_BRAKE")

        frames = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(6)]
        src = TwoHandCaptureSource(mirror=True, capture=_FakeCapture(frames), extractor=_FakeTwoHandExtractor())
        with tempfile.TemporaryDirectory() as tmp:
            out_path, stats = record_gesture_clip(
                label="INDEX_ACCEL",
                duration_s=2.0,
                countdown_s=0.0,
                output_dir=Path(tmp),
                preview=False,
                source=src,
                max_frames=4,
            )
            src.close()
            self.assertTrue(out_path.exists())
            self.assertEqual(stats["frames"], 4)
            self.assertEqual(stats["two_hand_pct"], 100.0)
            loaded = load_two_hand_csv(out_path)
            self.assertEqual(len(loaded), 4)
            self.assertTrue(all(lbl == "INDEX_ACCEL" for _, lbl in loaded))

    def test_interactive_camera_recorder_triggers_and_quits(self) -> None:
        frames = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(200)]
        src = TwoHandCaptureSource(mirror=True, capture=_FakeCapture(frames), extractor=_FakeTwoHandExtractor())
        keys = iter([ord("2"), ord("q")])
        with tempfile.TemporaryDirectory() as tmp:
            saved = run_interactive_camera_recorder(
                duration_s=0.005,
                countdown_s=0.0,
                output_dir=Path(tmp),
                preview=False,
                source=src,
                key_poll_fn=lambda: next(keys, ord("q")),
            )
            src.close()
            self.assertEqual(len(saved), 1)
            self.assertTrue(saved[0].exists())
            loaded = load_two_hand_csv(saved[0])
            self.assertGreaterEqual(len(loaded), 1)
            self.assertTrue(all(lbl == "FIST" for _, lbl in loaded))

    def test_audit_summary_detects_candidates(self) -> None:
        h_idx = HandObservation("left", "Left", 0.9, _make_hand_lms(0.25, 0.65, index_z=-0.60))
        h_pnk = HandObservation("right", "Right", 0.9, _make_hand_lms(0.75, 0.65, pinky_ext=1.4))
        records = [
            {
                "seq": 1,
                "t": 0.5,
                "num_hands": 2,
                "dx": 0.12,
                "wheel_deg": -12.0,
                "hands": [compute_hand_metrics(h_idx), compute_hand_metrics(h_pnk)],
            }
        ]
        summary = summarize_audit_frames("demo.mp4", 20.0, records)
        self.assertEqual(summary["hand_pct"]["2"], 100.0)
        self.assertEqual(summary["candidate_timestamps_s"]["cross_spin"], [0.5])
        self.assertEqual(summary["candidate_timestamps_s"]["index_accel"], [0.5])
        self.assertEqual(summary["candidate_timestamps_s"]["pinky_brake"], [0.5])


if __name__ == "__main__":
    unittest.main()
