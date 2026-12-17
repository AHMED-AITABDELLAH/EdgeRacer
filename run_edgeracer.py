"""Convenience launcher for the full EdgeRacer motion-control stack."""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from iot_device.sensor_client.phyphox_setup import detect_lan_ip, get_phyphox_address
from shared.config import DEFAULT_MQTT_PORT, PROJECT_ROOT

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

    cmds.append(("edge", [py, "-m", "edge_node.main"]))

    if not args.no_dashboard:
        cmds.append(("dash", [py, "-m", "edge_node.monitoring.dashboard"]))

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
            if tag == "iot":
                # Wait for edge_node (TensorFlow cold start) and destination before streaming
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
