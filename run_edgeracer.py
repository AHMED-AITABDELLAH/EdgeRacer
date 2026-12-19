"""Convenience launcher for the full EdgeRacer motion + optional vision control stack."""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from camera_device.camera_client.phone_web import build_pairing_url
from iot_device.sensor_client.phyphox_setup import detect_lan_ip, get_phyphox_address
from shared.config import DEFAULT_CAMERA_HTTP_PORT, DEFAULT_CAMERA_WS_PORT, DEFAULT_MQTT_PORT, PROJECT_ROOT

DEFAULT_MOSQUITTO_EXE = Path(r"C:\Program Files\mosquitto\mosquitto.exe")
MOSQUITTO_CONF = PROJECT_ROOT / "iot_device" / "sensor_client" / "mosquitto.conf"


def is_tcp_port_open(host: str, port: int, timeout: float = 0.3) -> bool:
    """Return True if a TCP listener is already accepting connections on host:port."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _stream_output(
    tag: str,
    proc: subprocess.Popen[str],
    ready_needle: str | None = None,
    ready_event: threading.Event | None = None,
) -> None:
    if proc.stdout is None:
        return
    for line in iter(proc.stdout.readline, ""):
        text = line.rstrip()
        if text:
            print(f"[{tag}] {text}", flush=True)
            if ready_needle and ready_event and ready_needle in text:
                ready_event.set()


def build_commands(args: argparse.Namespace, lan_ip: str) -> list[tuple[str, list[str]]]:
    """Build the ordered list of (tag, argv) commands to launch."""
    py = sys.executable
    cmds: list[tuple[str, list[str]]] = []

    dest_cmd = [py, "-m", "destination.main"]
    if args.dry_run:
        dest_cmd.append("--dry-run")
    if args.arrows:
        dest_cmd.append("--arrows")
    cmds.append(("dest", dest_cmd))

    edge_cmd = [py, "-m", "edge_node.main"]
    if getattr(args, "require_vision", False):
        edge_cmd.append("--require-vision")
    cmds.append(("edge", edge_cmd))

    vision_source = getattr(args, "vision_source", "none")
    http_port = getattr(args, "camera_http_port", DEFAULT_CAMERA_HTTP_PORT)
    ws_port = getattr(args, "camera_ws_port", DEFAULT_CAMERA_WS_PORT)

    if not args.no_dashboard:
        dash_cmd = [py, "-m", "edge_node.monitoring.dashboard"]
        if vision_source == "phone-web":
            dash_cmd.extend(["--pairing-url", build_pairing_url(lan_ip, http_port, ws_port)])
        cmds.append(("dash", dash_cmd))

    if args.replay is not None:
        iot_cmd = [
            py,
            "-m",
            "iot_device.sensor_client.sender",
            "--replay",
            str(args.replay),
            "--speed",
            str(args.speed),
        ]
        if getattr(args, "loop", False):
            iot_cmd.append("--loop")
    else:
        iot_cmd = [
            py,
            "-m",
            "iot_device.sensor_client.sender",
            "--mqtt-host",
            lan_ip,
            "--mqtt-port",
            str(args.mqtt_port),
        ]
    cmds.append(("iot", iot_cmd))

    if vision_source and vision_source != "none":
        cam_cmd = [py, "-m", "camera_device.camera_client.sender", "--source", vision_source]
        if vision_source == "webcam":
            cam_cmd.extend(["--camera-index", str(getattr(args, "camera_index", 0))])
            if getattr(args, "camera_preview", False):
                cam_cmd.append("--preview")
        elif vision_source == "phone-web":
            cam_cmd.extend(["--lan-ip", lan_ip, "--http-port", str(http_port), "--ws-port", str(ws_port)])
        elif vision_source == "synthetic":
            cam_cmd.extend(["--speed", str(args.speed)])
            if getattr(args, "loop", False):
                cam_cmd.append("--loop")
            if getattr(args, "vision_replay", None) is not None:
                cam_cmd.extend(["--replay", str(args.vision_replay)])
        cmds.append(("cam", cam_cmd))

    return cmds


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mqtt-host", help="MQTT broker host (defaults to auto-detected LAN IP)")
    parser.add_argument("--mqtt-port", type=int, default=DEFAULT_MQTT_PORT)
    parser.add_argument("--arrows", action="store_true", help="Use Arrow keys instead of WASD")
    parser.add_argument("--dry-run", action="store_true", help="Run destination without real OS key presses")
    parser.add_argument("--no-dashboard", action="store_true", help="Skip launching the Tkinter dashboard")
    parser.add_argument("--no-mosquitto", action="store_true", help="Do not auto-start Mosquitto")
    parser.add_argument("--replay", type=Path, help="Replay a recorded phyphox CSV instead of live MQTT")
    parser.add_argument("--speed", type=float, default=1.0, help="Replay speed multiplier (default: 1.0)")
    parser.add_argument("--loop", action="store_true", help="Loop replay streams continuously until dashboard/Ctrl+C")
    parser.add_argument("--vision-source", choices=("none", "synthetic", "webcam", "phone-web"), default="none")
    parser.add_argument("--vision-replay", type=Path, default=None, help="Optional landmark CSV for synthetic vision")
    parser.add_argument("--require-vision", action="store_true", help="Require active vision & OPEN_PALM activation")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--camera-preview", action="store_true")
    parser.add_argument("--camera-http-port", type=int, default=DEFAULT_CAMERA_HTTP_PORT)
    parser.add_argument("--camera-ws-port", type=int, default=DEFAULT_CAMERA_WS_PORT)
    args = parser.parse_args()

    lan_ip = args.mqtt_host or detect_lan_ip()
    procs: list[tuple[str, subprocess.Popen[str]]] = []

    try:
        if args.replay is None and not args.no_mosquitto:
            if is_tcp_port_open(lan_ip, args.mqtt_port):
                print(f"[mqtt] Broker already listening on {lan_ip}:{args.mqtt_port}", flush=True)
            elif DEFAULT_MOSQUITTO_EXE.exists():
                print(f"[mqtt] Starting Mosquitto on {lan_ip}:{args.mqtt_port}...", flush=True)
                mqtt_proc = subprocess.Popen(
                    [str(DEFAULT_MOSQUITTO_EXE), "-c", str(MOSQUITTO_CONF)],
                    cwd=str(PROJECT_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                procs.append(("mqtt", mqtt_proc))
                threading.Thread(target=_stream_output, args=("mqtt", mqtt_proc), daemon=True).start()
                time.sleep(0.5)
            else:
                print(f"[mqtt] Warning: {DEFAULT_MOSQUITTO_EXE} not found; start Mosquitto manually.", flush=True)

            try:
                xml_addr = get_phyphox_address()
                expected = f"{lan_ip}:{args.mqtt_port}"
                if xml_addr != expected:
                    print(
                        f"[info] Note: edgeracer_motion.phyphox points to {xml_addr}, "
                        f"detected LAN is {expected}. Run phyphox_setup --update if needed.",
                        flush=True,
                    )
            except Exception:
                pass

        edge_ready = threading.Event()
        dest_ready = threading.Event()

        for tag, cmd in build_commands(args, lan_ip):
            if tag in ("iot", "cam"):
                dest_ready.wait(timeout=10.0)
                edge_ready.wait(timeout=25.0)

            proc = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            procs.append((tag, proc))
            needle = (
                "EdgeNode listening on"
                if tag == "edge"
                else "Destination listening on"
                if tag == "dest"
                else None
            )
            ev = edge_ready if tag == "edge" else dest_ready if tag == "dest" else None
            threading.Thread(target=_stream_output, args=(tag, proc, needle, ev), daemon=True).start()

        print("EdgeRacer stack running. Press Ctrl+C to stop all components safely.", flush=True)
        while True:
            time.sleep(0.3)
            for tag, proc in procs:
                if tag == "dash" and proc.poll() is not None:
                    print("[launcher] Dashboard closed; shutting down stack...", flush=True)
                    return 0
                if args.replay is not None and tag == "iot" and proc.poll() is not None:
                    time.sleep(0.6)
                    return proc.returncode or 0
    except KeyboardInterrupt:
        print("\n[launcher] Stopping all EdgeRacer processes...", flush=True)
    finally:
        for _tag, proc in reversed(procs):
            if proc.poll() is None:
                proc.terminate()
        for _tag, proc in reversed(procs):
            if proc.poll() is None:
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
        print("[launcher] All processes stopped.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
