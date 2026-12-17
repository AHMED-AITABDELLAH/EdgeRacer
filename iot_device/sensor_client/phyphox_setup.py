"""Helper to inspect/update the laptop LAN IP inside edgeracer_motion.phyphox."""

from __future__ import annotations

import argparse
import socket
import xml.etree.ElementTree as ET
from pathlib import Path

from shared.config import DEFAULT_MQTT_PORT, PROJECT_ROOT

PHYPHOX_PATH = PROJECT_ROOT / "iot_device" / "sensor_client" / "edgeracer_motion.phyphox"


def detect_lan_ip() -> str:
    """Best-effort detection of the laptop's active LAN IPv4 address."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    return socket.gethostbyname(socket.gethostname())


def get_phyphox_address(xml_path: Path = PHYPHOX_PATH) -> str:
    tree = ET.parse(xml_path)
    conn = tree.getroot().find("./network/connection")
    if conn is None or "address" not in conn.attrib:
        raise ValueError(f"Missing <network><connection address=...> in {xml_path}")
    return conn.attrib["address"]


def update_phyphox_address(ip: str, port: int = DEFAULT_MQTT_PORT, xml_path: Path = PHYPHOX_PATH) -> str:
    """Update the MQTT broker address in ``edgeracer_motion.phyphox`` and validate XML."""
    new_addr = f"{ip}:{port}"
    tree = ET.parse(xml_path)
    root = tree.getroot()
    conn = root.find("./network/connection")
    if conn is None:
        raise ValueError(f"Missing <network><connection> in {xml_path}")
    conn.set("address", new_addr)
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)
    # Re-parse to guarantee well-formed XML
    ET.parse(xml_path)
    return new_addr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", help="Explicit IPv4 address to write (defaults to auto-detected LAN IP)")
    parser.add_argument("--port", type=int, default=DEFAULT_MQTT_PORT)
    parser.add_argument("--update", action="store_true", help="Write the detected/specified IP into edgeracer_motion.phyphox")
    args = parser.parse_args()

    current = get_phyphox_address()
    detected = args.ip or detect_lan_ip()
    print(f"Current phyphox broker address: {current}")
    print(f"Detected laptop LAN IPv4:       {detected}")
    if args.update:
        updated = update_phyphox_address(detected, args.port)
        print(f"Updated {PHYPHOX_PATH} -> {updated}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
