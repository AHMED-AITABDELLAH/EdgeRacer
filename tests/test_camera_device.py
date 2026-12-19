"""Step 7.1 & 7.3 recorder tests: dependency smoke test, webcam error/shutdown, and synthetic recorder."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from camera_device.camera_client.acquisition import (
    CameraUnavailableError,
    SyntheticLandmarkSource,
    WebcamLandmarkSource,
    check_vision_dependencies,
    draw_landmarks_overlay,
    load_landmark_csv,
    validate_bgr_frame,
)
from camera_device.camera_client.camera_config import CameraClientConfig
from camera_device.camera_client.recorder import record_synthetic_session
from ml.data_generation.vision_simulator import HandPoseParams, synthesize_hand_landmarks


class _FakeCapture:
    def __init__(self, frames: list[np.ndarray], opened: bool = True) -> None:
        self._frames = list(frames)
        self._opened = opened
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802
        return self._opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._frames:
            return False, None
        return True, self._frames.pop(0)

    def release(self) -> None:
        self.released = True


class _FakeExtractor:
    def __init__(self) -> None:
        self.closed = False
        pose = HandPoseParams(
            index=(0.1, 0.1, 0.05, -0.2),
            middle=(0.1, 0.1, 0.05, 0.0),
            ring=(0.1, 0.1, 0.05, 0.15),
            pinky=(0.1, 0.1, 0.05, 0.3),
            thumb=(0.8, 0.1, 0.05, 0.0),
        )
        pts = synthesize_hand_landmarks(pose, noise_std=0.0)
        self._lms = tuple((float(p[0]), float(p[1]), float(p[2])) for p in pts)

    def extract(self, rgb_frame: np.ndarray, timestamp_ms: int):
        assert rgb_frame.ndim == 3 and rgb_frame.shape[2] == 3
        return True, "Right", 0.97, self._lms

    def close(self) -> None:
        self.closed = True


class TestCameraDevice(unittest.TestCase):
    def test_dependency_import_smoke(self) -> None:
        versions = check_vision_dependencies()
        self.assertIn("opencv", versions)
        self.assertIn("mediapipe", versions)
        self.assertIn("websockets", versions)

    def test_frame_validation_and_overlay(self) -> None:
        good = np.zeros((120, 160, 3), dtype=np.uint8)
        self.assertEqual(validate_bgr_frame(good).shape, (120, 160, 3))
        with self.assertRaises(CameraUnavailableError):
            validate_bgr_frame(np.zeros((120, 160), dtype=np.uint8))
        with self.assertRaises(CameraUnavailableError):
            validate_bgr_frame(np.zeros((120, 160, 3), dtype=np.float32))

        ext = _FakeExtractor()
        _, _, _, lms = ext.extract(good, 0)
        vis = draw_landmarks_overlay(good, lms, status_text="OK")
        self.assertEqual(vis.shape, good.shape)

    def test_webcam_source_unavailable_and_clean_shutdown(self) -> None:
        cfg = CameraClientConfig(source="webcam", camera_index=99)
        with self.assertRaises(CameraUnavailableError):
            WebcamLandmarkSource(cfg, capture=_FakeCapture([], opened=False), extractor=_FakeExtractor())

        frame = np.full((240, 320, 3), 128, dtype=np.uint8)
        cap = _FakeCapture([frame, frame])
        ext = _FakeExtractor()
        with WebcamLandmarkSource(cfg, capture=cap, extractor=ext, preview=False) as cam:
            msg, quit_req = cam.read_frame()
            self.assertFalse(quit_req)
            self.assertTrue(msg.hand_present)
            self.assertEqual(msg.source, "webcam")
            self.assertEqual(len(msg.landmarks), 21)
        self.assertTrue(cap.released)
        self.assertTrue(ext.closed)

    def test_synthetic_recorder_and_csv_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = record_synthetic_session("OPEN_PALM", n_frames=15, seed=7, output_dir=Path(tmp))
            self.assertTrue(out.exists())
            loaded = load_landmark_csv(out)
            self.assertEqual(len(loaded), 15)
            self.assertTrue(all(lbl == "OPEN_PALM" for _, lbl in loaded))
            src = SyntheticLandmarkSource(csv_path=out)
            self.assertEqual(len(src), 15)


if __name__ == "__main__":
    unittest.main()
