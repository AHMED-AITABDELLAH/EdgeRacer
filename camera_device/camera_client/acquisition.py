"""Camera capture, MediaPipe hand-landmark extraction, and synthetic/CSV landmark sources."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Iterator, Protocol

import numpy as np

from camera_device.camera_client.camera_config import CameraClientConfig
from shared.config import NUM_HAND_LANDMARKS, VALID_GESTURES
from shared.messages import HandLandmarkFrameMessage

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


class CameraUnavailableError(RuntimeError):
    """Raised when a local camera cannot be opened or returns invalid frames."""


class LandmarkExtractor(Protocol):
    """Protocol for extracting 21 hand landmarks from an RGB image frame."""

    def extract(
        self, rgb_frame: np.ndarray, timestamp_ms: int
    ) -> tuple[bool, str, float, tuple[tuple[float, float, float], ...]]:
        ...

    def close(self) -> None:
        ...


def check_vision_dependencies() -> dict[str, str]:
    """Verify OpenCV, MediaPipe, and WebSockets imports and return exact installed versions."""
    import cv2
    import mediapipe as mp
    import websockets

    if not hasattr(mp, "tasks") or not hasattr(mp.tasks, "vision") or not hasattr(mp.tasks.vision, "HandLandmarker"):
        raise RuntimeError("Installed mediapipe package does not expose mp.tasks.vision.HandLandmarker")

    return {
        "opencv": str(cv2.__version__),
        "mediapipe": str(mp.__version__),
        "websockets": str(websockets.__version__),
    }


def validate_bgr_frame(frame: Any) -> np.ndarray:
    """Validate OpenCV BGR frame shape and dtype."""
    if not isinstance(frame, np.ndarray):
        raise CameraUnavailableError(f"Expected numpy.ndarray frame, got {type(frame).__name__}")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[0] < 16 or frame.shape[1] < 16:
        raise CameraUnavailableError(f"Invalid camera frame shape: {frame.shape}")
    if frame.dtype != np.uint8:
        raise CameraUnavailableError(f"Expected uint8 frame dtype, got {frame.dtype}")
    return frame


def draw_landmarks_overlay(
    bgr_frame: np.ndarray,
    landmarks: tuple[tuple[float, float, float], ...],
    status_text: str = "",
) -> np.ndarray:
    """Draw 21 hand landmarks, skeleton connections, and status text onto a BGR frame."""
    import cv2

    out = bgr_frame.copy()
    h, w = out.shape[:2]
    if len(landmarks) == NUM_HAND_LANDMARKS:
        pts_px = [(int(round(pt[0] * w)), int(round(pt[1] * h))) for pt in landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(out, pts_px[a], pts_px[b], (56, 189, 248), 2)
        for idx, (px, py) in enumerate(pts_px):
            color = (34, 197, 94) if idx in (0, 4, 8, 12, 16, 20) else (248, 250, 252)
            cv2.circle(out, (px, py), 4, color, -1)
    if status_text:
        cv2.putText(out, status_text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return out


class MediaPipeHandExtractor:
    """MediaPipe Tasks HandLandmarker wrapper for single-hand extraction."""

    def __init__(
        self,
        model_path: Path,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        import mediapipe as mp

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"MediaPipe hand_landmarker.task model not found at {model_path}. "
                "Download Google's hand_landmarker.task or use --source synthetic / --source phone-web."
            )
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._mp = mp
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def extract(
        self, rgb_frame: np.ndarray, timestamp_ms: int
    ) -> tuple[bool, str, float, tuple[tuple[float, float, float], ...]]:
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect_for_video(mp_image, int(timestamp_ms))
        if not result.hand_landmarks:
            return False, "Unknown", 0.0, ()
        lms = tuple((float(lm.x), float(lm.y), float(lm.z)) for lm in result.hand_landmarks[0])
        handedness = "Unknown"
        conf = 0.9
        if result.handedness and result.handedness[0]:
            cat = result.handedness[0][0]
            name = str(getattr(cat, "category_name", "Unknown"))
            if name in ("Left", "Right"):
                handedness = name
            conf = float(getattr(cat, "score", 0.9))
        return True, handedness, max(0.0, min(1.0, conf)), lms

    def close(self) -> None:
        self._landmarker.close()


class WebcamLandmarkSource:
    """Laptop webcam capture source emitting sequenced HandLandmarkFrameMessage frames."""

    def __init__(
        self,
        config: CameraClientConfig,
        capture: Any | None = None,
        extractor: LandmarkExtractor | None = None,
        preview: bool = False,
    ) -> None:
        import cv2

        self._cv2 = cv2
        self.config = config
        self.preview = preview
        self._cap = capture if capture is not None else cv2.VideoCapture(config.camera_index)
        if self._cap is None or not self._cap.isOpened():
            raise CameraUnavailableError(
                f"Unable to open webcam at camera_index={config.camera_index}. "
                "Check camera permissions or availability."
            )
        self._extractor = extractor or MediaPipeHandExtractor(
            model_path=config.hand_landmarker_model,
            min_detection_confidence=config.min_detection_confidence,
            min_presence_confidence=config.min_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self._sequence = 0
        self._last_frame_t = time.monotonic()
        self._fps = 0.0
        self._closed = False

    def read_frame(self) -> tuple[HandLandmarkFrameMessage, bool]:
        """Capture one frame, extract landmarks, and return ``(message, should_quit)``."""
        if self._closed:
            raise CameraUnavailableError("WebcamLandmarkSource is already closed")
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            raise CameraUnavailableError("Failed to read frame from webcam")
        bgr = validate_bgr_frame(bgr)

        now_mono = time.monotonic()
        dt = max(1e-4, now_mono - self._last_frame_t)
        self._fps = 0.85 * self._fps + 0.15 * (1.0 / dt) if self._fps > 0 else (1.0 / dt)
        self._last_frame_t = now_mono

        rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
        ts_ms = int(now_mono * 1000.0)
        hand_present, handedness, conf, lms = self._extractor.extract(rgb, ts_ms)

        self._sequence += 1
        msg = HandLandmarkFrameMessage(
            device_id=self.config.device_id,
            sequence=self._sequence,
            timestamp=time.time(),
            source="webcam",
            hand_present=hand_present,
            handedness=handedness,
            detector_confidence=conf,
            landmarks=lms,
        )

        should_quit = False
        if self.preview:
            age_ms = (time.monotonic() - now_mono) * 1000.0
            status = f"FPS:{self._fps:.1f} Age:{age_ms:.1f}ms Hand:{handedness if hand_present else 'NONE'}"
            vis = draw_landmarks_overlay(bgr, lms, status_text=status)
            self._cv2.imshow("EdgeRacer Camera Smoke Test (press q to quit)", vis)
            if (self._cv2.waitKey(1) & 0xFF) == ord("q"):
                should_quit = True

        return msg, should_quit

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._cap is not None:
                self._cap.release()
        finally:
            try:
                self._extractor.close()
            finally:
                if self.preview:
                    self._cv2.destroyAllWindows()

    def __enter__(self) -> WebcamLandmarkSource:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def save_landmark_csv(
    csv_path: Path,
    frames: list[tuple[HandLandmarkFrameMessage, str]],
) -> Path:
    """Save labeled HandLandmarkFrameMessage sequence to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "sequence",
        "timestamp",
        "source",
        "hand_present",
        "handedness",
        "detector_confidence",
        "label",
    ]
    for i in range(NUM_HAND_LANDMARKS):
        header.extend([f"x{i}", f"y{i}", f"z{i}"])

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for msg, label in frames:
            if label not in VALID_GESTURES:
                raise ValueError(f"Invalid gesture label {label!r}")
            row: list[Any] = [
                msg.sequence,
                f"{msg.timestamp:.6f}",
                msg.source,
                int(msg.hand_present),
                msg.handedness,
                f"{msg.detector_confidence:.5f}",
                label,
            ]
            if msg.hand_present:
                for x, y, z in msg.landmarks:
                    row.extend([f"{x:.6f}", f"{y:.6f}", f"{z:.6f}"])
            else:
                row.extend([0.0] * (NUM_HAND_LANDMARKS * 3))
            writer.writerow(row)
    return csv_path


def load_landmark_csv(csv_path: Path) -> list[tuple[HandLandmarkFrameMessage, str]]:
    """Load labeled HandLandmarkFrameMessage sequence from CSV."""
    frames: list[tuple[HandLandmarkFrameMessage, str]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            hand_present = bool(int(row["hand_present"]))
            lms: tuple[tuple[float, float, float], ...] = ()
            if hand_present:
                lms = tuple(
                    (float(row[f"x{i}"]), float(row[f"y{i}"]), float(row[f"z{i}"]))
                    for i in range(NUM_HAND_LANDMARKS)
                )
            msg = HandLandmarkFrameMessage(
                device_id=csv_path.stem,
                sequence=int(row["sequence"]),
                timestamp=float(row["timestamp"]),
                source=row.get("source", "synthetic") or "synthetic",
                hand_present=hand_present,
                handedness=row.get("handedness", "Unknown") or "Unknown",
                detector_confidence=float(row.get("detector_confidence", 0.0)),
                landmarks=lms,
            )
            label = row.get("label", "NONE") or "NONE"
            frames.append((msg, label))
    return frames


class SyntheticLandmarkSource:
    """Synthetic landmark stream source (from CSV clip or continuous simulator)."""

    def __init__(
        self,
        frames: list[tuple[HandLandmarkFrameMessage, str]] | None = None,
        csv_path: Path | None = None,
        seed: int = 100,
        fps: float = 30.0,
    ) -> None:
        if frames is not None:
            self._frames = list(frames)
        elif csv_path is not None:
            self._frames = load_landmark_csv(csv_path)
        else:
            from ml.data_generation.vision_simulator import generate_continuous_vision_session

            self._frames = generate_continuous_vision_session(seed=seed, fps=fps)

    def iter_frames(self) -> Iterator[tuple[HandLandmarkFrameMessage, str]]:
        yield from self._frames

    def __len__(self) -> int:
        return len(self._frames)
