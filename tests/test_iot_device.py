"""Unit and integration tests for iot_device sensor acquisition and UDP sender."""

from __future__ import annotations

import json
import socket
import unittest
from pathlib import Path

from iot_device.sensor_client.acquisition import (
    StreamAligner,
    align_streams_to_grid,
    load_phyphox_csv,
    parse_phyphox_payload,
)
from iot_device.sensor_client.sender import MotionUdpSender, replay_csv
from iot_device.sensor_client.sensor_config import SensorClientConfig
from shared.config import PROJECT_ROOT
from shared.messages import MotionBatchMessage


class TestIotDevice(unittest.TestCase):
    def test_parse_phyphox_payload_valid_and_invalid(self) -> None:
        payload = json.dumps(
            {
                "accT": [0.0, 0.01],
                "accX": [9.4, 9.4],
                "accY": [0.9, 0.9],
                "accZ": [-2.2, -2.2],
                "gyrT": [0.0, 0.01],
                "gyrX": [0.0, 0.01],
                "gyrY": [0.0, -0.01],
                "gyrZ": [0.1, 0.2],
            }
        ).encode("utf-8")
        acc, gyr = parse_phyphox_payload(payload)
        self.assertEqual(len(acc), 2)
        self.assertEqual(len(gyr), 2)

        # Unequal lengths must fail
        bad = json.dumps({"accT": [0.0, 0.01], "accX": [1.0], "accY": [1.0, 2.0], "accZ": [1.0, 2.0]})
        with self.assertRaises(ValueError):
            parse_phyphox_payload(bad)

        # NaN must fail
        bad_nan = '{"accT":[0.0],"accX":[NaN],"accY":[0.0],"accZ":[0.0]}'
        with self.assertRaises(ValueError):
            parse_phyphox_payload(bad_nan)

    def test_stream_aligner_asynchronous_rates(self) -> None:
        # Simulate acc at ~95 Hz and gyr at ~105 Hz over 0.5s
        acc = [(i / 95.0, 9.4, 0.9, -2.2) for i in range(50)]
        gyr = [(i / 105.0, 0.0, 0.0, 0.5) for i in range(55)]
        aligner = StreamAligner(sample_rate_hz=100)
        batch1 = aligner.add_samples(acc[:25], gyr[:28])
        batch2 = aligner.add_samples(acc[25:], gyr[28:])
        combined = batch1 + batch2
        self.assertGreaterEqual(len(combined), 45)
        # Verify uniform 10 ms spacing
        dts = [round(combined[i + 1].t - combined[i].t, 6) for i in range(len(combined) - 1)]
        self.assertTrue(all(abs(dt - 0.01) < 1e-5 for dt in dts))

    def test_load_all_real_phyphox_clips(self) -> None:
        real_dir = PROJECT_ROOT / "ml" / "datasets" / "raw" / "real"
        csv_files = sorted(real_dir.glob("*.csv"))
        self.assertEqual(len(csv_files), 9, "Expected 9 real phyphox clips on disk")
        for csv_file in csv_files:
            samples = load_phyphox_csv(csv_file, sample_rate_hz=100)
            self.assertGreater(len(samples), 900, f"Too few aligned samples in {csv_file.name}")

    def test_udp_sender_and_replay_loopback(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("127.0.0.1", 0))
        sock.settimeout(2.0)
        port = sock.getsockname()[1]
        try:
            real_clip = next((PROJECT_ROOT / "ml" / "datasets" / "raw" / "real").glob("neutral_*.csv"))
            cfg = SensorClientConfig(edge_host="127.0.0.1", edge_port=port, batch_samples=50)
            batches = replay_csv(real_clip, cfg, realtime=False)
            self.assertGreater(batches, 10)

            raw, _ = sock.recvfrom(65535)
            msg = MotionBatchMessage.from_json(raw)
            self.assertEqual(msg.sequence, 1)
            self.assertEqual(len(msg.samples), 50)
        finally:
            sock.close()


if __name__ == "__main__":
    unittest.main()
