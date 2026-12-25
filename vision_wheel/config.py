"""Isolated configuration constants for the vision_wheel 7-gesture system."""

from __future__ import annotations

from pathlib import Path

VISION_WHEEL_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = VISION_WHEEL_ROOT.parent

# Read-only reuse of existing pretrained MediaPipe hand landmarker asset
HAND_LANDMARKER_TASK = PROJECT_ROOT / "camera_device" / "models" / "hand_landmarker.task"

# Isolated datasets, audit outputs, and models inside vision_wheel/
DATASETS_DIR = VISION_WHEEL_ROOT / "datasets"
RAW_RECORDINGS_DIR = DATASETS_DIR / "raw"
AUDIT_OUTPUT_DIR = DATASETS_DIR / "audit"
MODELS_DIR = VISION_WHEEL_ROOT / "models"

# Per-hand static pose classes (used by the Step 3 pose classifier)
STATIC_POSE_CLASSES: tuple[str, ...] = (
    "FIST",
    "INDEX_ACCEL",
    "PINKY_BRAKE",
    "THUMBS_UP",
    "THUMBS_DOWN",
)

# Full 7-gesture / control recording menu (includes two-hand dynamic/spatial controls)
RECORDABLE_GESTURES: tuple[tuple[str, str], ...] = (
    ("STEER", "Two fists holding wheel, turning left/center/right"),
    ("FIST", "Neutral two-fist wheel grip (steady center)"),
    ("INDEX_ACCEL", "BOTH hands point index finger toward camera while steering left/right"),
    ("PINKY_BRAKE", "BOTH hands point pinky finger toward camera while steering left/right"),
    ("THUMBS_UP_RIGHT", "RIGHT hand ONLY thumbs up (Controller ON)"),
    ("THUMBS_DOWN_RIGHT", "RIGHT hand ONLY thumbs down (Controller OFF)"),
    ("THUMBS_UP_BOTH", "BOTH hands thumbs up while holding wheel (Nitro)"),
    ("CROSS_SPIN", "Swap/cross both fists into crossed position (double-tap Spin)"),
)
VALID_RECORD_LABELS: tuple[str, ...] = tuple(name for name, _ in RECORDABLE_GESTURES)

NUM_HAND_LANDMARKS: int = 21
MAX_HANDS: int = 2
VALID_SOURCES: tuple[str, ...] = ("webcam", "video", "synthetic")
VALID_HANDEDNESS: tuple[str, ...] = ("Left", "Right", "Unknown")
VALID_SLOTS: tuple[str, ...] = ("left", "right", "unknown")

DEFAULT_RECORD_DURATION_S: float = 10.0
DEFAULT_COUNTDOWN_S: float = 3.0
DEFAULT_TARGET_FPS: float = 30.0
DEFAULT_STEER_DEADZONE: float = 0.14  # ~6 deg wiggle room at max_steer_deg=45.0
DEFAULT_MAX_STEER_DEG: float = 45.0   # wider wheel range for smoother fine steering
