"""Record labelled phyphox MQTT clips to ml/datasets/raw/real/."""

from __future__ import annotations

import argparse
import csv
import re
import threading
import time
from datetime import datetime
from pathlib import Path

import paho.mqtt.client as mqtt

from iot_device.sensor_client.acquisition import parse_phyphox_payload
from shared.config import DEFAULT_MQTT_HOST, DEFAULT_MQTT_PORT, MQTT_MOTION_TOPIC, PROJECT_ROOT

REAL_DATA_DIR = PROJECT_ROOT / "ml" / "datasets" / "raw" / "real"
LABEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def measured_rate(rows: list[tuple[str, float, float, float, float]], sensor: str) -> float | None:
    timestamps = sorted({row[1] for row in rows if row[0] == sensor})
    if len(timestamps) < 2 or timestamps[-1] <= timestamps[0]:
        return None
    return (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="Clip label, e.g. steer_left_hold")
    parser.add_argument("--duration", required=True, type=float, help="Recording duration in seconds")
    parser.add_argument("--host", default=DEFAULT_MQTT_HOST)
    parser.add_argument("--port", default=DEFAULT_MQTT_PORT, type=int)
    args = parser.parse_args()

    if not LABEL_PATTERN.fullmatch(args.label):
        parser.error("--label may contain only letters, digits, underscores, and hyphens")
    if args.duration <= 0:
        parser.error("--duration must be greater than zero")

    rows: list[tuple[str, float, float, float, float]] = []
    errors: list[str] = []
    lock = threading.Lock()
    finished = threading.Event()

    def on_connect(client: mqtt.Client, _userdata: object, _flags: object, reason_code: object, _props: object) -> None:
        if getattr(reason_code, "value", reason_code) != 0:
            errors.append(f"MQTT connection failed: {reason_code}")
            finished.set()
            return
        client.subscribe(MQTT_MOTION_TOPIC)

    def on_message(_client: mqtt.Client, _userdata: object, message: mqtt.MQTTMessage) -> None:
        try:
            acc_rows, gyr_rows = parse_phyphox_payload(message.payload)
        except ValueError as exc:
            errors.append(str(exc))
            return
        with lock:
            rows.extend(("acc", *r) for r in acc_rows)
            rows.extend(("gyr", *r) for r in gyr_rows)

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"edgeracer-recorder-{int(time.time())}")
    client.on_connect = on_connect
    client.on_message = on_message
    try:
        client.connect(args.host, args.port, keepalive=30)
        client.loop_start()
        print(f"Recording '{args.label}' for {args.duration:g}s on {args.host}:{args.port} ({MQTT_MOTION_TOPIC})")
        finished.wait(args.duration)
    except (OSError, TimeoutError) as exc:
        print(f"Could not connect to MQTT broker at {args.host}:{args.port}: {exc}")
        return 1
    finally:
        client.disconnect()
        client.loop_stop()

    if errors:
        print(f"Warning: rejected {len(errors)} malformed message(s); first: {errors[0]}")
    if not rows:
        print("No samples received; no clip file was written.")
        return 1

    REAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    output_path = REAL_DATA_DIR / f"{args.label}_{timestamp}.csv"
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("sensor", "t", "x", "y", "z"))
        writer.writerows(sorted(rows, key=lambda r: (r[1], r[0])))

    print(f"Saved {len(rows):,} samples to {output_path}")
    for sensor, name in (("acc", "accelerometer"), ("gyr", "gyroscope")):
        rate = measured_rate(rows, sensor)
        print(f"{name}: {rate:.2f} Hz" if rate is not None else f"{name}: insufficient samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
