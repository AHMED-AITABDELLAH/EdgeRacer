"""Send MotionBatchMessage packets from Smartphone 1 (live MQTT or CSV replay) to edge_node."""

from __future__ import annotations

import argparse
import socket
import time
from pathlib import Path

from iot_device.sensor_client.acquisition import StreamAligner, load_phyphox_csv
from iot_device.sensor_client.sensor_config import SensorClientConfig
from shared.messages import MotionBatchMessage, MotionSample


class MotionUdpSender:
    """Lightweight UDP JSON sender for MotionBatchMessage."""

    def __init__(
        self,
        host: str,
        port: int,
        device_id: str = "motion-phone",
    ) -> None:
        self.address = (host, port)
        self.device_id = device_id
        self.sequence = 0
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send_samples(self, samples: list[MotionSample] | tuple[MotionSample, ...]) -> MotionBatchMessage:
        if not samples:
            raise ValueError("Cannot send an empty sample batch")
        self.sequence += 1
        msg = MotionBatchMessage(
            device_id=self.device_id,
            sequence=self.sequence,
            timestamp=time.time(),
            samples=tuple(samples),
        )
        self._sock.sendto(msg.to_json().encode("utf-8"), self.address)
        return msg

    def close(self) -> None:
        self._sock.close()

    def __enter__(self) -> MotionUdpSender:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def replay_csv(
    csv_path: Path,
    config: SensorClientConfig,
    realtime: bool = True,
    speed: float = 1.0,
    loop: bool = False,
) -> int:
    """Replay a recorded phyphox CSV to edge_node as MotionBatchMessage packets."""
    samples = load_phyphox_csv(csv_path, sample_rate_hz=config.sample_rate_hz)
    if not samples:
        raise ValueError(f"No aligned samples found in {csv_path}")

    batch_dt = config.batch_samples / float(config.sample_rate_hz)
    sent_batches = 0
    with MotionUdpSender(config.edge_host, config.edge_port, config.device_id) as sender:
        try:
            while True:
                for idx in range(0, len(samples), config.batch_samples):
                    batch = samples[idx : idx + config.batch_samples]
                    sender.send_samples(batch)
                    sent_batches += 1
                    if realtime and speed > 0:
                        time.sleep(batch_dt / speed)
                if not loop:
                    break
        except KeyboardInterrupt:
            pass
    return sent_batches


def bridge_mqtt_to_edge(config: SensorClientConfig) -> int:
    """Subscribe to phyphox MQTT batches, align to 100 Hz, and forward via UDP to edge_node."""
    import paho.mqtt.client as mqtt

    aligner = StreamAligner(sample_rate_hz=config.sample_rate_hz)
    sender = MotionUdpSender(config.edge_host, config.edge_port, config.device_id)

    def on_connect(client: mqtt.Client, _userdata: object, _flags: object, reason_code: object, _props: object) -> None:
        if getattr(reason_code, "value", reason_code) != 0:
            print(f"MQTT connection failed: {reason_code}", flush=True)
            return
        client.subscribe(config.mqtt_topic)
        print(
            f"Bridging MQTT {config.mqtt_host}:{config.mqtt_port} ({config.mqtt_topic}) "
            f"-> UDP {config.edge_host}:{config.edge_port}",
            flush=True,
        )

    def on_message(_client: mqtt.Client, _userdata: object, message: mqtt.MQTTMessage) -> None:
        try:
            aligned = aligner.add_phyphox_payload(message.payload)
        except ValueError:
            return
        for idx in range(0, len(aligned), config.batch_samples):
            sender.send_samples(aligned[idx : idx + config.batch_samples])

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id=f"edgeracer-iot-bridge-{int(time.time())}",
    )
    client.on_connect = on_connect
    client.on_message = on_message
    try:
        client.connect(config.mqtt_host, config.mqtt_port, keepalive=30)
        client.loop_forever()
    except KeyboardInterrupt:
        print("Stopped motion bridge.")
    finally:
        client.disconnect()
        sender.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="Replay a phyphox CSV instead of live MQTT")
    parser.add_argument("--speed", type=float, default=1.0, help="Replay speed multiplier (default: 1.0)")
    parser.add_argument("--loop", action="store_true", help="Loop CSV replay continuously until stopped")
    parser.add_argument("--mqtt-host", default=SensorClientConfig.mqtt_host)
    parser.add_argument("--mqtt-port", type=int, default=SensorClientConfig.mqtt_port)
    parser.add_argument("--edge-host", default=SensorClientConfig.edge_host)
    parser.add_argument("--edge-port", type=int, default=SensorClientConfig.edge_port)
    args = parser.parse_args()

    cfg = SensorClientConfig(
        mqtt_host=args.mqtt_host,
        mqtt_port=args.mqtt_port,
        edge_host=args.edge_host,
        edge_port=args.edge_port,
    )
    if args.replay is not None:
        batches = replay_csv(args.replay, cfg, realtime=True, speed=args.speed, loop=args.loop)
        print(f"Replayed {batches} batches from {args.replay}")
        return 0
    return bridge_mqtt_to_edge(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
