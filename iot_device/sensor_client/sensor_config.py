"""Configuration for the Smartphone 1 motion sensor client."""

from __future__ import annotations

from dataclasses import dataclass

from shared.config import (
    DEFAULT_EDGE_HOST,
    DEFAULT_EDGE_MOTION_PORT,
    DEFAULT_MQTT_HOST,
    DEFAULT_MQTT_PORT,
    MQTT_MOTION_TOPIC,
    SAMPLE_RATE_HZ,
)


@dataclass(frozen=True)
class SensorClientConfig:
    device_id: str = "motion-phone"
    mqtt_host: str = DEFAULT_MQTT_HOST
    mqtt_port: int = DEFAULT_MQTT_PORT
    mqtt_topic: str = MQTT_MOTION_TOPIC
    edge_host: str = DEFAULT_EDGE_HOST
    edge_port: int = DEFAULT_EDGE_MOTION_PORT
    sample_rate_hz: int = SAMPLE_RATE_HZ
    batch_samples: int = 5  # 50 ms at 100 Hz
