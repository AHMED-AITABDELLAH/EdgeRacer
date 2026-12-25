"""Two-hand MediaPipe capture source, spatial slot assignment, overlay, and CSV I/O."""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from vision_wheel.config import (
    HAND_LANDMARKER_TASK,
    NUM_HAND_LANDMARKS,
    VALID_RECORD_LABELS,
)
from vision_wheel.messages import HandObservation, TwoHandFrameMessage

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


class CaptureUnavailableError(RuntimeError):
    """Raised when a webcam or video file cannot be opened or read."""


class TwoHandExtractor(Protocol):
    """Protocol for extracting 0..2 raw hand detections from an RGB frame."""

    def extract(
        self, rgb_frame: np.ndarray, timestamp_ms: int
    ) -> list[tuple[str, float, tuple[tuple[float, float, float], ...]]]:
        ...

    def close(self) -> None:
        ...


def validate_bgr_frame(frame: Any) -> np.ndarray:
    if not isinstance(frame, np.ndarray):
        raise CaptureUnavailableError(f"Expected numpy.ndarray frame, got {type(frame).__name__}")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[0] < 16 or frame.shape[1] < 16:
        raise CaptureUnavailableError(f"Invalid frame shape: {frame.shape}")
    if frame.dtype != np.uint8:
        raise CaptureUnavailableError(f"Expected uint8 frame dtype, got {frame.dtype}")
    return frame


def assign_spatial_slots(
    raw_hands: list[tuple[str, float, tuple[tuple[float, float, float], ...]]],
    prev_left_xy: tuple[float, float] | None = None,
    prev_right_xy: tuple[float, float] | None = None,
) -> tuple[HandObservation, ...]:
    """Assign spatial ``left`` / ``right`` slots without trusting flipped fist handedness."""
    if not raw_hands:
        return ()

    if len(raw_hands) == 1:
        mp_hand, conf, lms = raw_hands[0]
        wx, wy = lms[0][0], lms[0][1]
        slot = "unknown"
        if prev_left_xy is not None and prev_right_xy is not None:
            dl = math.hypot(wx - prev_left_xy[0], wy - prev_left_xy[1])
            dr = math.hypot(wx - prev_right_xy[0], wy - prev_right_xy[1])
            if min(dl, dr) < 0.22:
                slot = "left" if dl <= dr else "right"
        if slot == "unknown":
            if wx < 0.45:
                slot = "left"
            elif wx > 0.55:
                slot = "right"
        return (HandObservation(slot=slot, mediapipe_handedness=mp_hand, confidence=conf, landmarks=lms),)

    # Two hands: sort left-to-right by wrist X
    ordered = sorted(raw_hands[:2], key=lambda item: item[2][0][0])
    left_item, right_item = ordered[0], ordered[1]
    return (
        HandObservation(
            slot="left",
            mediapipe_handedness=left_item[0],
            confidence=left_item[1],
            landmarks=left_item[2],
        ),
        HandObservation(
            slot="right",
            mediapipe_handedness=right_item[0],
            confidence=right_item[1],
            landmarks=right_item[2],
        ),
    )


def compute_hand_metrics(hand: HandObservation) -> dict[str, float]:
    """Compute compact 3D depth and extension diagnostics for one hand."""
    pts = np.asarray(hand.landmarks, dtype=np.float64)
    wrist = pts[0]
    palm_scale = max(1e-4, float(np.linalg.norm(pts[9] - wrist)))
    thumb_vec = pts[4] - pts[2]
    thumb_len = max(1e-4, float(np.linalg.norm(thumb_vec)))
    return {
        "wrist_x": float(wrist[0]),
        "wrist_y": float(wrist[1]),
        "palm_scale": palm_scale,
        "thumb_w": float(np.linalg.norm(pts[4] - wrist)) / palm_scale,
        "index_w": float(np.linalg.norm(pts[8] - wrist)) / palm_scale,
        "middle_w": float(np.linalg.norm(pts[12] - wrist)) / palm_scale,
        "ring_w": float(np.linalg.norm(pts[16] - wrist)) / palm_scale,
        "pinky_w": float(np.linalg.norm(pts[20] - wrist)) / palm_scale,
        "index_z": float(pts[8, 2] - pts[5, 2]) / palm_scale,
        "pinky_z": float(pts[20, 2] - pts[17, 2]) / palm_scale,
        "thumb_up_cos": float(-thumb_vec[1] / thumb_len),
    }


def compute_wheel_metrics(hands: tuple[HandObservation, ...]) -> dict[str, float | None]:
    """Compute two-hand wrist separation ``dx`` and wheel angle in degrees."""
    if len(hands) < 2:
        return {"dx": None, "wheel_deg": None}
    left_h, right_h = sorted(hands[:2], key=lambda h: h.wrist_xy[0])
    lx, ly = left_h.wrist_xy
    rx, ry = right_h.wrist_xy
    dx = rx - lx
    dy = ry - ly
    wheel_deg = math.degrees(math.atan2(dy, max(1e-4, dx)))
    return {"dx": float(dx), "wheel_deg": float(wheel_deg)}


def draw_two_hand_overlay(
    bgr_frame: np.ndarray,
    msg: TwoHandFrameMessage,
    status_lines: tuple[str, ...] = (),
    guide_box: bool = True,
    footer_lines: tuple[str, ...] = (),
) -> np.ndarray:
    """Draw 2-hand skeletons, steering wheel line, framing guide, and HUD text."""
    import cv2

    out = bgr_frame.copy()
    h, w = out.shape[:2]

    if guide_box:
        x1, y1 = int(0.10 * w), int(0.28 * h)
        x2, y2 = int(0.90 * w), int(0.88 * h)
        box_col = (34, 197, 94) if msg.num_hands == 2 else (0, 191, 255) if msg.num_hands == 1 else (68, 68, 239)
        cv2.rectangle(out, (x1, y1), (x2, y2), box_col, 2)

    slot_colors = {
        "left": (248, 189, 56),   # cyan-blue in BGR
        "right": (94, 197, 34),   # green in BGR
        "unknown": (0, 215, 255), # amber in BGR
    }

    for hand in msg.hands:
        col = slot_colors.get(hand.slot, (255, 255, 255))
        pts_px = [(int(round(pt[0] * w)), int(round(pt[1] * h))) for pt in hand.landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(out, pts_px[a], pts_px[b], col, 2)
        for idx, (px, py) in enumerate(pts_px):
            r = 5 if idx in (0, 4, 8, 20) else 3
            cv2.circle(out, (px, py), r, (255, 255, 255) if idx not in (4, 8, 20) else col, -1)
        wx, wy = pts_px[0]
        cv2.putText(
            out,
            f"{hand.slot.upper()} ({hand.mediapipe_handedness[0]})",
            (max(8, wx - 30), max(20, wy - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            col,
            2,
        )

    if msg.num_hands == 2:
        left_h, right_h = sorted(msg.hands, key=lambda item: item.wrist_xy[0])
        p1 = (int(round(left_h.wrist_xy[0] * w)), int(round(left_h.wrist_xy[1] * h)))
        p2 = (int(round(right_h.wrist_xy[0] * w)), int(round(right_h.wrist_xy[1] * h)))
        wm = compute_wheel_metrics(msg.hands)
        dx = wm["dx"] or 0.0
        line_col = (0, 165, 255) if dx <= 0.18 else (255, 255, 255)
        cv2.line(out, p1, p2, line_col, 3)

    if status_lines:
        banner_h = 26 * len(status_lines) + 14
        cv2.rectangle(out, (0, 0), (w, min(h, banner_h)), (15, 23, 42), -1)
        for idx, line in enumerate(status_lines):
            cv2.putText(
                out,
                line,
                (12, 24 + idx * 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (248, 250, 252),
                2,
            )

    if footer_lines:
        line_h = 22
        footer_h = line_h * len(footer_lines) + 12
        y0 = max(0, h - footer_h)
        cv2.rectangle(out, (0, y0), (w, h), (15, 23, 42), -1)
        for idx, line in enumerate(footer_lines):
            cv2.putText(
                out,
                line,
                (12, y0 + 20 + idx * line_h),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (203, 213, 225),
                1,
            )
    return out


class MediaPipeTwoHandExtractor:
    """MediaPipe Tasks HandLandmarker wrapper configured for up to 2 hands."""

    def __init__(
        self,
        model_path: Path = HAND_LANDMARKER_TASK,
        min_detection_confidence: float = 0.35,
        min_presence_confidence: float = 0.35,
        min_tracking_confidence: float = 0.35,
        use_video_mode: bool = True,
    ) -> None:
        import mediapipe as mp

        if not Path(model_path).exists():
            raise FileNotFoundError(f"MediaPipe hand_landmarker.task not found at {model_path}")

        mode = mp.tasks.vision.RunningMode.VIDEO if use_video_mode else mp.tasks.vision.RunningMode.IMAGE
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mode,
            num_hands=2,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._mp = mp
        self._use_video_mode = use_video_mode
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms = -1

    def extract(
        self, rgb_frame: np.ndarray, timestamp_ms: int
    ) -> list[tuple[str, float, tuple[tuple[float, float, float], ...]]]:
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
        if self._use_video_mode:
            ts = max(self._last_ts_ms + 1, int(timestamp_ms))
            self._last_ts_ms = ts
            result = self._landmarker.detect_for_video(mp_image, ts)
        else:
            result = self._landmarker.detect(mp_image)

        if not result.hand_landmarks:
            return []

        detections: list[tuple[str, float, tuple[tuple[float, float, float], ...]]] = []
        for idx, hand_lms in enumerate(result.hand_landmarks[:2]):
            lms = tuple((float(lm.x), float(lm.y), float(lm.z)) for lm in hand_lms)
            handedness = "Unknown"
            conf = 0.9
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                name = str(getattr(cat, "category_name", "Unknown"))
                if name in ("Left", "Right"):
                    handedness = name
                conf = float(getattr(cat, "score", 0.9))
            detections.append((handedness, max(0.0, min(1.0, conf)), lms))
        return detections

    def close(self) -> None:
        self._landmarker.close()


class TwoHandCaptureSource:
    """Reads frames from a webcam or video file and emits TwoHandFrameMessage."""

    def __init__(
        self,
        camera_index: int = 0,
        video_path: Path | None = None,
        mirror: bool = True,
        device_id: str | None = None,
        capture: Any | None = None,
        extractor: TwoHandExtractor | None = None,
        use_video_mode: bool = True,
        min_confidence: float = 0.35,
    ) -> None:
        import cv2

        self._cv2 = cv2
        self.video_path = Path(video_path) if video_path is not None else None
        self.source_kind = "video" if self.video_path is not None else "webcam"
        self.device_id = device_id or (self.video_path.stem if self.video_path is not None else f"webcam-{camera_index}")
        self.mirror = mirror

        if capture is not None:
            self._cap = capture
        elif self.video_path is not None:
            if not self.video_path.exists():
                raise CaptureUnavailableError(f"Video file not found: {self.video_path}")
            self._cap = cv2.VideoCapture(str(self.video_path))
        else:
            self._cap = cv2.VideoCapture(camera_index)

        if self._cap is None or not self._cap.isOpened():
            target = str(self.video_path) if self.video_path is not None else f"camera_index={camera_index}"
            raise CaptureUnavailableError(f"Unable to open capture source ({target})")

        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if self.fps <= 1.0:
            self.fps = 30.0
        self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        self._extractor = extractor or MediaPipeTwoHandExtractor(
            min_detection_confidence=min_confidence,
            min_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
            use_video_mode=use_video_mode,
        )
        self._sequence = 0
        self._prev_left_xy: tuple[float, float] | None = None
        self._prev_right_xy: tuple[float, float] | None = None
        self._closed = False

    def read_frame(self) -> tuple[TwoHandFrameMessage, np.ndarray] | None:
        """Read next frame; returns ``None`` at end of video file."""
        if self._closed:
            raise CaptureUnavailableError("TwoHandCaptureSource is already closed")
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            if self.source_kind == "video":
                return None
            raise CaptureUnavailableError("Failed to read frame from webcam")

        bgr = validate_bgr_frame(bgr)
        if self.mirror:
            bgr = self._cv2.flip(bgr, 1)

        if self.source_kind == "video":
            ts_s = self._sequence / self.fps
            ts_ms = int(round(ts_s * 1000.0))
        else:
            ts_s = time.time()
            ts_ms = int(round(time.monotonic() * 1000.0))

        rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
        raw_hands = self._extractor.extract(rgb, ts_ms)
        hands = assign_spatial_slots(raw_hands, self._prev_left_xy, self._prev_right_xy)

        for hand in hands:
            if hand.slot == "left":
                self._prev_left_xy = hand.wrist_xy
            elif hand.slot == "right":
                self._prev_right_xy = hand.wrist_xy

        self._sequence += 1
        msg = TwoHandFrameMessage(
            device_id=self.device_id,
            sequence=self._sequence,
            timestamp=ts_s,
            source=self.source_kind,
            hands=hands,
        )
        return msg, bgr

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._cap is not None:
                self._cap.release()
        finally:
            self._extractor.close()

    def __enter__(self) -> TwoHandCaptureSource:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def _csv_header() -> list[str]:
    cols = ["sequence", "timestamp", "source", "label", "num_hands"]
    for h_idx in range(2):
        prefix = f"h{h_idx}"
        cols.extend([f"{prefix}_present", f"{prefix}_slot", f"{prefix}_mp_handedness", f"{prefix}_confidence"])
        for lm_idx in range(NUM_HAND_LANDMARKS):
            cols.extend([f"{prefix}_x{lm_idx}", f"{prefix}_y{lm_idx}", f"{prefix}_z{lm_idx}"])
    return cols


def save_two_hand_csv(
    csv_path: Path | str,
    rows: list[tuple[TwoHandFrameMessage, str]],
) -> Path:
    """Save labeled 0..2 hand landmark frames to CSV."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(_csv_header())
        for msg, label in rows:
            if label not in VALID_RECORD_LABELS:
                raise ValueError(f"Invalid label {label!r}; expected one of {VALID_RECORD_LABELS}")
            row: list[Any] = [
                msg.sequence,
                f"{msg.timestamp:.6f}",
                msg.source,
                label,
                msg.num_hands,
            ]
            for h_idx in range(2):
                if h_idx < msg.num_hands:
                    hand = msg.hands[h_idx]
                    row.extend([1, hand.slot, hand.mediapipe_handedness, f"{hand.confidence:.5f}"])
                    for x, y, z in hand.landmarks:
                        row.extend([f"{x:.6f}", f"{y:.6f}", f"{z:.6f}"])
                else:
                    row.extend([0, "unknown", "Unknown", "0.00000"])
                    row.extend([0.0] * (NUM_HAND_LANDMARKS * 3))
            writer.writerow(row)
    return path


def load_two_hand_csv(csv_path: Path | str) -> list[tuple[TwoHandFrameMessage, str]]:
    """Load labeled 0..2 hand landmark frames from CSV."""
    path = Path(csv_path)
    rows: list[tuple[TwoHandFrameMessage, str]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            hands: list[HandObservation] = []
            for h_idx in range(2):
                prefix = f"h{h_idx}"
                if int(raw[f"{prefix}_present"]) == 1:
                    lms = tuple(
                        (
                            float(raw[f"{prefix}_x{lm_idx}"]),
                            float(raw[f"{prefix}_y{lm_idx}"]),
                            float(raw[f"{prefix}_z{lm_idx}"]),
                        )
                        for lm_idx in range(NUM_HAND_LANDMARKS)
                    )
                    hands.append(
                        HandObservation(
                            slot=raw[f"{prefix}_slot"],
                            mediapipe_handedness=raw[f"{prefix}_mp_handedness"],
                            confidence=float(raw[f"{prefix}_confidence"]),
                            landmarks=lms,
                        )
                    )
            msg = TwoHandFrameMessage(
                device_id=path.stem,
                sequence=int(raw["sequence"]),
                timestamp=float(raw["timestamp"]),
                source=raw["source"],
                hands=tuple(hands),
            )
            rows.append((msg, raw["label"]))
    return rows
