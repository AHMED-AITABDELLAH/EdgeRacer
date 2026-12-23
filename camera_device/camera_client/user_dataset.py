"""Append explicitly labeled, right-hand-only landmark samples to the local vision dataset."""

from __future__ import annotations

import csv
import threading
from datetime import datetime, timezone
from pathlib import Path

from shared.config import NUM_HAND_LANDMARKS, PROJECT_ROOT, STATIC_GESTURES
from shared.messages import HandLandmarkFrameMessage

USER_VISION_DIR = PROJECT_ROOT / "ml" / "datasets" / "raw" / "vision" / "user_samples"


class UserLandmarkRecorder:
    """Append one user-labeled right-hand frame per explicit capture request; never stores images."""

    HEADER = ["timestamp_utc", "label", "handedness", "detector_confidence"] + [
        name for i in range(NUM_HAND_LANDMARKS) for name in (f"x{i}", f"y{i}", f"z{i}")
    ]

    def __init__(self, path: Path = USER_VISION_DIR / "right_hand_samples.csv") -> None:
        self.path = path
        self._lock = threading.Lock()
        self.counts = {label: 0 for label in STATIC_GESTURES}
        if self.path.exists():
            with self.path.open("r", newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    label = row.get("label", "")
                    if label in self.counts:
                        self.counts[label] += 1
        self.samples_saved = sum(self.counts.values())

    def save(self, frame: HandLandmarkFrameMessage, label: str) -> int:
        """Persist one explicitly requested right-hand landmark sample for a static label."""
        if label not in STATIC_GESTURES:
            raise ValueError(f"label must be one of {STATIC_GESTURES}")
        if not frame.hand_present:
            raise ValueError("No hand present in captured frame")
        if frame.handedness != "Right":
            raise ValueError("Only the right hand can be recorded for game actions")
        if len(frame.landmarks) != NUM_HAND_LANDMARKS:
            raise ValueError(f"Expected {NUM_HAND_LANDMARKS} landmarks")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            needs_header = not self.path.exists() or self.path.stat().st_size == 0
            with self.path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                if needs_header:
                    writer.writerow(self.HEADER)
                writer.writerow([
                    datetime.now(timezone.utc).isoformat(),
                    label,
                    frame.handedness,
                    f"{frame.detector_confidence:.6f}",
                    *(f"{coord:.8f}" for point in frame.landmarks for coord in point),
                ])
            self.samples_saved += 1
            self.counts[label] += 1
            return self.samples_saved
