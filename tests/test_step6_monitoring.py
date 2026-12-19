"""Step 6 tests: telemetry serialization, resource monitor, dashboard, and phyphox setup."""

from __future__ import annotations

import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from edge_node.monitoring.dashboard import (
    SteeringDashboardApp,
    TelemetryUdpListener,
    wheel_angle_deg,
)
from edge_node.monitoring.metrics import EdgeTelemetry, ResourceMonitor
from iot_device.sensor_client.phyphox_setup import (
    PHYPHOX_PATH,
    get_phyphox_address,
    update_phyphox_address,
)
from iot_device.sensor_client.sender import replay_csv
from iot_device.sensor_client.sensor_config import SensorClientConfig
from shared.config import PROJECT_ROOT

REAL_DIR = PROJECT_ROOT / "ml" / "datasets" / "raw" / "real"


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestStep6Monitoring(unittest.TestCase):
    def test_telemetry_roundtrip_and_resource_monitor(self) -> None:
        mon = ResourceMonitor()
        cpu, ram = mon.sample()
        self.assertGreaterEqual(cpu, 0.0)
        self.assertGreater(ram, 0.0)

        tel = EdgeTelemetry(
            loop_hz=50.0,
            inference_ms=0.02,
            mode="active",
            steering=-0.45,
            longitudinal=0.72,
            packets_received=120,
            packets_rejected=1,
            cpu_percent=cpu,
            memory_mb=ram,
            gyro=(0.01, -0.02, 0.35),
            accel=(9.1, -2.3, 0.4),
            timestamp=1234.5,
            vision_status="active",
            vision_source="synthetic",
            hand_present=True,
            vision_gesture="SWIRL",
            vision_confidence=0.91,
            swirl_count=2,
            last_swirl_dir="CW",
        )
        decoded = EdgeTelemetry.from_json(tel.to_json())
        self.assertEqual(decoded.mode, "active")
        self.assertAlmostEqual(decoded.steering, -0.45)
        self.assertAlmostEqual(decoded.longitudinal, 0.72)
        self.assertEqual(decoded.gyro, (0.01, -0.02, 0.35))
        self.assertEqual(decoded.vision_status, "active")
        self.assertEqual(decoded.vision_gesture, "SWIRL")
        self.assertEqual(decoded.swirl_count, 2)
        with self.assertRaises(ValueError):
            EdgeTelemetry.from_json(b"{bad json")

    def test_telemetry_listener_and_stale_fallback(self) -> None:
        rx = TelemetryUdpListener("127.0.0.1", 0, stale_s=0.15)
        try:
            tel, stale = rx.snapshot()
            self.assertTrue(stale)
            self.assertEqual(tel.mode, "waiting")

            self.assertFalse(rx.ingest_bytes(b"not-json"))
            msg = EdgeTelemetry(mode="active", steering=0.6, longitudinal=-0.5, packets_received=10)
            self.assertTrue(rx.ingest_bytes(msg.to_json().encode("utf-8")))
            tel, stale = rx.snapshot()
            self.assertFalse(stale)
            self.assertEqual(tel.mode, "active")
            self.assertAlmostEqual(tel.steering, 0.6)

            time.sleep(0.2)
            tel, stale = rx.snapshot()
            self.assertTrue(stale)
            self.assertEqual(tel.mode, "stale")
        finally:
            rx.stop()

    def test_wheel_angle_and_dashboard_draw_smoke(self) -> None:
        self.assertAlmostEqual(wheel_angle_deg(-1.0), -135.0)
        self.assertAlmostEqual(wheel_angle_deg(0.0), 0.0)
        self.assertAlmostEqual(wheel_angle_deg(1.5), 135.0)

        rx = TelemetryUdpListener("127.0.0.1", 0)
        app = SteeringDashboardApp(rx, pairing_url="http://192.168.1.10:8443/?ws=ws://192.168.1.10:8765")
        try:
            app.root.withdraw()
            self.assertIn("192.168.1.10:8443", app.pairing_var.get())
            app._draw(EdgeTelemetry(mode="active", steering=-0.65, longitudinal=0.8, vision_status="active", hand_present=True, vision_gesture="OPEN_PALM", vision_confidence=0.95))
            app._draw(EdgeTelemetry(mode="active", steering=0.45, longitudinal=-0.9, vision_status="active", hand_present=True, vision_gesture="SWIRL", swirl_count=1, last_swirl_dir="CW", nitro_active=True))
            app.root.update_idletasks()
        finally:
            app._on_close()

    def test_phyphox_xml_valid_and_ip_update(self) -> None:
        addr = get_phyphox_address(PHYPHOX_PATH)
        self.assertIn(":", addr)
        with tempfile.TemporaryDirectory() as tmp:
            copy_path = Path(tmp) / "test.phyphox"
            shutil.copy2(PHYPHOX_PATH, copy_path)
            updated = update_phyphox_address("192.168.1.99", 1883, copy_path)
            self.assertEqual(updated, "192.168.1.99:1883")
            self.assertEqual(get_phyphox_address(copy_path), "192.168.1.99:1883")

    def test_edge_node_streams_live_telemetry_to_monitor_port(self) -> None:
        edge_port = _free_udp_port()
        vis_port = _free_udp_port()
        dest_port = _free_udp_port()
        mon_port = _free_udp_port()

        listener = TelemetryUdpListener("127.0.0.1", mon_port, stale_s=1.0)
        listener.start()
        edge_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "edge_node.main",
                "--listen-port",
                str(edge_port),
                "--vision-port",
                str(vis_port),
                "--dest-port",
                str(dest_port),
                "--monitor-port",
                str(mon_port),
                "--rate-hz",
                "50",
                "--quiet",
            ],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            assert edge_proc.stdout is not None
            deadline = time.monotonic() + 25.0
            ready = False
            while time.monotonic() < deadline:
                line = edge_proc.stdout.readline()
                if "EdgeNode listening on" in line:
                    ready = True
                    break
            self.assertTrue(ready, "edge_node did not start in time")

            cfg = SensorClientConfig(edge_host="127.0.0.1", edge_port=edge_port)
            csv_files = sorted(REAL_DIR.glob("*.csv"))
            neu_csv = next(f for f in csv_files if f.name.startswith("neutral_"))
            right_csv = next(f for f in csv_files if f.name.startswith("steer_right_hold_"))

            replay_csv(neu_csv, cfg, realtime=True, speed=4.0)
            time.sleep(0.65)
            replay_csv(right_csv, cfg, realtime=True, speed=4.0)
            time.sleep(0.25)

            tel, stale = listener.snapshot()
            self.assertFalse(stale)
            self.assertEqual(tel.mode, "active")
            self.assertGreater(tel.steering, 0.40)
            self.assertGreater(tel.memory_mb, 0.0)
        finally:
            edge_proc.terminate()
            edge_proc.communicate(timeout=5)
            listener.stop()


if __name__ == "__main__":
    unittest.main()
