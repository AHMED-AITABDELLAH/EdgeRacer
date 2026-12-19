"""Configuration for the Smartphone 2 / webcam vision client."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from shared.config import (
    DEFAULT_CAMERA_HTTP_PORT,
    DEFAULT_CAMERA_WS_PORT,
    DEFAULT_EDGE_HOST,
    DEFAULT_EDGE_VISION_PORT,
    PROJECT_ROOT,
)

DEFAULT_HAND_LANDMARKER_TASK = PROJECT_ROOT / "camera_device" / "models" / "hand_landmarker.task"


@dataclass(frozen=True)
class CameraClientConfig:
    source: str = "synthetic"  # "webcam", "phone-web", or "synthetic"
    device_id: str = "camera-device"
    camera_index: int = 0
    edge_host: str = DEFAULT_EDGE_HOST
    edge_port: int = DEFAULT_EDGE_VISION_PORT
    http_host: str = "0.0.0.0"
    http_port: int = DEFAULT_CAMERA_HTTP_PORT
    ws_port: int = DEFAULT_CAMERA_WS_PORT
    target_fps: float = 30.0
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    hand_landmarker_model: Path = DEFAULT_HAND_LANDMARKER_TASK
    use_tls: bool = False
    cert_path: Path | None = None
    key_path: Path | None = None
