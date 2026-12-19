"""Send HandLandmarkFrameMessage / VisionEventMessage packets from camera_device to edge_node."""

from __future__ import annotations

import argparse
import socket
import time
from pathlib import Path

from camera_device.camera_client.acquisition import (
    SyntheticLandmarkSource,
    WebcamLandmarkSource,
    check_vision_dependencies,
)
from camera_device.camera_client.camera_config import CameraClientConfig
from camera_device.camera_client.phone_web import PhoneWebLandmarkServer, build_pairing_url
from iot_device.sensor_client.phyphox_setup import detect_lan_ip
from shared.messages import HandLandmarkFrameMessage, VisionEventMessage


class VisionUdpSender:
    """Lightweight UDP JSON sender for HandLandmarkFrameMessage and VisionEventMessage."""

    def __init__(self, host: str, port: int, device_id: str = "camera-device") -> None:
        self.address = (host, port)
        self.device_id = device_id
        self.sequence = 0
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send_landmark_frame(self, frame: HandLandmarkFrameMessage) -> HandLandmarkFrameMessage:
        self._sock.sendto(frame.to_json().encode("utf-8"), self.address)
        return frame

    def send_vision_event(
        self,
        gesture: str,
        confidence: float,
        player_present: bool = True,
        event_id: str = "",
        direction: str = "",
    ) -> VisionEventMessage:
        self.sequence += 1
        msg = VisionEventMessage(
            device_id=self.device_id,
            sequence=self.sequence,
            timestamp=time.time(),
            gesture=gesture,
            confidence=confidence,
            player_present=player_present,
            event_id=event_id,
            direction=direction,
        )
        self._sock.sendto(msg.to_json().encode("utf-8"), self.address)
        return msg

    def close(self) -> None:
        self._sock.close()

    def __enter__(self) -> VisionUdpSender:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def replay_synthetic_landmarks(
    config: CameraClientConfig,
    csv_path: Path | None = None,
    realtime: bool = True,
    speed: float = 1.0,
    seed: int = 100,
    loop: bool = False,
) -> int:
    """Stream synthetic or CSV-recorded HandLandmarkFrameMessage frames to edge_node."""
    source = SyntheticLandmarkSource(csv_path=csv_path, seed=seed, fps=config.target_fps)
    dt = 1.0 / max(1.0, config.target_fps)
    sent = 0
    seq = 0
    with VisionUdpSender(config.edge_host, config.edge_port, config.device_id) as sender:
        try:
            while True:
                for frame, _label in source.iter_frames():
                    seq += 1
                    # Refresh timestamp to current wall clock for live edge freshness checks
                    live_frame = HandLandmarkFrameMessage(
                        device_id=frame.device_id,
                        sequence=seq,
                        timestamp=time.time(),
                        source=frame.source,
                        hand_present=frame.hand_present,
                        handedness=frame.handedness,
                        detector_confidence=frame.detector_confidence,
                        landmarks=frame.landmarks,
                    )
                    sender.send_landmark_frame(live_frame)
                    sent += 1
                    if realtime and speed > 0:
                        time.sleep(dt / speed)
                if not loop:
                    break
        except KeyboardInterrupt:
            pass
    return sent


def run_webcam_stream(config: CameraClientConfig, preview: bool = False) -> int:
    """Capture frames from laptop webcam, extract landmarks, and stream to edge_node."""
    period = 1.0 / max(1.0, config.target_fps)
    with (
        WebcamLandmarkSource(config, preview=preview) as cam,
        VisionUdpSender(config.edge_host, config.edge_port, config.device_id) as sender,
    ):
        print(
            f"Webcam streaming camera_index={config.camera_index} -> UDP {config.edge_host}:{config.edge_port}",
            flush=True,
        )
        try:
            while True:
                t0 = time.monotonic()
                frame, should_quit = cam.read_frame()
                sender.send_landmark_frame(frame)
                if should_quit:
                    break
                elapsed = time.monotonic() - t0
                if elapsed < period:
                    time.sleep(period - elapsed)
        except KeyboardInterrupt:
            print("Stopped webcam stream.", flush=True)
    return 0


def run_phone_web_bridge(config: CameraClientConfig, lan_ip: str | None = None) -> int:
    """Serve Smartphone 2 browser camera page and forward WebSocket landmarks to edge_node."""
    resolved_ip = lan_ip or detect_lan_ip()
    with VisionUdpSender(config.edge_host, config.edge_port, config.device_id) as sender:
        server = PhoneWebLandmarkServer(
            on_frame=sender.send_landmark_frame,
            http_host=config.http_host,
            http_port=config.http_port,
            ws_port=config.ws_port,
            use_tls=config.use_tls,
            cert_path=config.cert_path,
            key_path=config.key_path,
        )
        with server:
            url = build_pairing_url(resolved_ip, server.bound_http_port, server.bound_ws_port, config.use_tls)
            print(f"Smartphone 2 Camera Web Server listening -> {url}", flush=True)
            print(f"Forwarding landmarks -> UDP {config.edge_host}:{config.edge_port}", flush=True)
            if not config.use_tls:
                print(
                    "Note: Plain HTTP on LAN may block mobile browser camera permission; "
                    "pass --tls --cert ... --key ... for HTTPS or use Synthetic Test Mode on the page.",
                    flush=True,
                )
            try:
                while True:
                    time.sleep(1.0)
            except KeyboardInterrupt:
                print("Stopped Smartphone 2 camera bridge.", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("webcam", "phone-web", "synthetic"), default="synthetic")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--preview", action="store_true", help="Show OpenCV 21-point landmark preview window")
    parser.add_argument("--smoke-test", action="store_true", help="Verify vision dependencies and exit")
    parser.add_argument("--replay", type=Path, help="Replay a recorded landmark CSV in synthetic mode")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--loop", action="store_true", help="Loop synthetic landmark stream continuously")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--edge-host", default=CameraClientConfig.edge_host)
    parser.add_argument("--edge-port", type=int, default=CameraClientConfig.edge_port)
    parser.add_argument("--http-port", type=int, default=CameraClientConfig.http_port)
    parser.add_argument("--ws-port", type=int, default=CameraClientConfig.ws_port)
    parser.add_argument("--lan-ip", default=None, help="Explicit LAN IP for Smartphone 2 pairing URL")
    parser.add_argument("--tls", action="store_true")
    parser.add_argument("--cert", type=Path, default=None)
    parser.add_argument("--key", type=Path, default=None)
    args = parser.parse_args()

    if args.smoke_test:
        versions = check_vision_dependencies()
        print(f"Vision dependencies OK: {versions}", flush=True)
        return 0

    cfg = CameraClientConfig(
        source=args.source,
        camera_index=args.camera_index,
        edge_host=args.edge_host,
        edge_port=args.edge_port,
        http_port=args.http_port,
        ws_port=args.ws_port,
        target_fps=args.fps,
        use_tls=args.tls,
        cert_path=args.cert,
        key_path=args.key,
    )
    if args.source == "webcam":
        return run_webcam_stream(cfg, preview=args.preview)
    if args.source == "phone-web":
        return run_phone_web_bridge(cfg, lan_ip=args.lan_ip)

    sent = replay_synthetic_landmarks(
        cfg,
        csv_path=args.replay,
        realtime=True,
        speed=args.speed,
        seed=args.seed,
        loop=args.loop,
    )
    print(f"Streamed {sent} synthetic landmark frames to {cfg.edge_host}:{cfg.edge_port}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
