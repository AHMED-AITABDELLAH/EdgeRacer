"""Shared configuration constants for EdgeRacer."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Sensor pipeline constants
SENSOR_CHANNELS: tuple[str, ...] = (
    "gyro_x",
    "gyro_y",
    "gyro_z",
    "accel_x",
    "accel_y",
    "accel_z",
)
SAMPLE_RATE_HZ: int = 100
WINDOW_SECONDS: float = 1.0
WINDOW_SAMPLES: int = int(SAMPLE_RATE_HZ * WINDOW_SECONDS)

# Safety & freshness timeouts (seconds)
STALE_MOTION_TIMEOUT_S: float = 0.50
STALE_VISION_TIMEOUT_S: float = 2.00
STALE_CONTROL_TIMEOUT_S: float = 0.50

# Network defaults (local / LAN)
DEFAULT_MQTT_HOST: str = "127.0.0.1"
DEFAULT_MQTT_PORT: int = 1883
MQTT_MOTION_TOPIC: str = "edgeracer/motion/raw"

DEFAULT_EDGE_HOST: str = "127.0.0.1"
DEFAULT_EDGE_MOTION_PORT: int = 5555
DEFAULT_EDGE_VISION_PORT: int = 5557
DEFAULT_MONITOR_PORT: int = 5558

DEFAULT_DEST_HOST: str = "127.0.0.1"
DEFAULT_DEST_PORT: int = 5556

# Default Asphalt Legends keyboard bindings (configurable; verify once game is installed)
DEFAULT_KEY_BINDINGS: dict[str, str] = {
    "steer_left": "A",
    "steer_right": "D",
    "accelerate": "W",
    "brake": "S",
    "nitro": "SPACE",
    # Drift disabled until the target game's binding is verified. None prevents
    # accidental reuse of the brake key, which is also "S".
    "drift": "",
}

# Valid discrete vision gestures (used when camera modality is enabled)
STATIC_GESTURES: tuple[str, ...] = (
    "NONE",
    "OPEN_PALM",
    "POINTING_UP",
    "THUMBS_UP",
    "PEACE_SIGN",
)
VALID_GESTURES: tuple[str, ...] = (*STATIC_GESTURES, "SWIRL")

# Camera / hand-landmark constants
NUM_HAND_LANDMARKS: int = 21
LANDMARK_FEATURE_DIM: int = NUM_HAND_LANDMARKS * 3
VALID_CAMERA_SOURCES: tuple[str, ...] = ("webcam", "phone-web", "synthetic")
VALID_HANDEDNESS: tuple[str, ...] = ("Left", "Right", "Unknown")
DEFAULT_CAMERA_HTTP_PORT: int = 8443
DEFAULT_CAMERA_WS_PORT: int = 8765
