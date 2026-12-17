"""Step 5 tests: session restart recovery, smoothness metrics, and multi-process E2E replay."""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import unittest

from destination.receiver.control_receiver import ControlUdpReceiver
from edge_node.receiver.udp_receiver import MotionUdpReceiver
from iot_device.sensor_client.sender import replay_csv
from iot_device.sensor_client.sensor_config import SensorClientConfig
from ml.evaluation.verify_smoothness import run_verification
from shared.config import PROJECT_ROOT
from shared.messages import ControlStateMessage, MotionBatchMessage, MotionSample

REAL_DIR = PROJECT_ROOT / "ml" / "datasets" / "raw" / "real"


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_line(proc: subprocess.Popen[str], needle: str, timeout_s: float = 20.0) -> list[str]:
    """Read stdout lines until ``needle`` appears or timeout expires."""
    lines: list[str] = []
    deadline = time.monotonic() + timeout_s
    assert proc.stdout is not None
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                break
            time.sleep(0.05)
            continue
        lines.append(line)
        if needle in line:
            return lines
    raise AssertionError(f"Timed out waiting for {needle!r}; captured:\n{''.join(lines)}")


class TestStep5Verification(unittest.TestCase):
    def test_motion_and_control_receivers_recover_on_sender_restart(self) -> None:
        edge_rx = MotionUdpReceiver("127.0.0.1", 0)
        dest_rx = ControlUdpReceiver("127.0.0.1", 0)
        try:
            sample = MotionSample(0.0, 0.0, 0.0, 0.0, 9.81, 0.0, 0.0)
            # Session 1 reaches sequence 50
            b50 = MotionBatchMessage("motion-phone", 50, 1.0, (sample,)).to_json().encode("utf-8")
            self.assertTrue(edge_rx.ingest_bytes(b50))
            # Out-of-order packet immediately after is rejected
            b10 = MotionBatchMessage("motion-phone", 10, 1.1, (sample,)).to_json().encode("utf-8")
            self.assertFalse(edge_rx.ingest_bytes(b10))

            # Simulate sender restart after >0.5s gap with sequence=1
            edge_rx._last_received_monotonic -= 1.0
            b1 = MotionBatchMessage("motion-phone", 1, 2.0, (sample,)).to_json().encode("utf-8")
            self.assertTrue(edge_rx.ingest_bytes(b1))

            # Same for ControlUdpReceiver
            c50 = ControlStateMessage(50, 1.0, True, steering=0.5, longitudinal=0.0).to_json().encode("utf-8")
            self.assertTrue(dest_rx.ingest_bytes(c50))
            c10 = ControlStateMessage(10, 1.1, True, steering=0.5, longitudinal=0.0).to_json().encode("utf-8")
            self.assertFalse(dest_rx.ingest_bytes(c10))
            dest_rx._last_received_monotonic -= 1.0
            c1 = ControlStateMessage(1, 2.0, True, steering=-0.4, longitudinal=0.0).to_json().encode("utf-8")
            self.assertTrue(dest_rx.ingest_bytes(c1))
            latest, _ = dest_rx.current_state()
            self.assertIsNotNone(latest)
            self.assertAlmostEqual(latest.steering, -0.4)
        finally:
            edge_rx.stop()
            dest_rx.stop()

    def test_smoothness_and_latency_benchmarks(self) -> None:
        report = run_verification()
        syn = report["synthetic_trajectory"]
        lat = report["pipeline_tick_latency_ms"]
        real = report["real_clips"]

        self.assertGreaterEqual(syn["steer_corr"], 0.98)
        self.assertGreaterEqual(syn["sbend_corr"], 0.98)
        self.assertLessEqual(syn["sbend_lag_ms"], 20.0)
        self.assertLessEqual(syn["neutral_std_smooth"], 0.005)
        self.assertGreaterEqual(syn["jerk_reduction_pct"], 25.0)
        self.assertLessEqual(lat["p95"], 5.0)

        self.assertAlmostEqual(real["neutral"]["end_steer_median"], 0.0, places=2)
        self.assertAlmostEqual(real["neutral"]["end_long_median"], 0.0, places=2)
        self.assertLess(real["steer_left_hold"]["end_steer_median"], -0.35)
        self.assertGreater(real["steer_right_hold"]["end_steer_median"], 0.45)
        self.assertLess(real["pull_hold"]["end_long_median"], -0.80)
        self.assertLess(abs(real["pull_hold"]["end_steer_median"]), 0.10)
        self.assertGreater(real["push_hold"]["peak_long_max"], 0.70)
        self.assertLess(real["left_pull"]["end_steer_median"], -0.40)
        self.assertLess(real["left_pull"]["end_long_median"], -0.55)
        self.assertGreater(real["right_pull"]["end_steer_median"], 0.55)
        self.assertLess(real["right_pull"]["end_long_median"], -0.75)

    def test_fast_snap_back_to_center_zero_lag(self) -> None:
        import numpy as np
        from edge_node.motion_inference.predictor import TFLiteMotionPredictor
        from ml.data_generation.physics_simulator import GRAVITY, _rot_z

        dt = 0.01
        n = 360
        steer = np.zeros(n)
        steer[150:175] = [-0.8 * (10 * (i / 24) ** 3 - 15 * (i / 24) ** 4 + 6 * (i / 24) ** 5) for i in range(25)]
        steer[175:275] = -0.8
        steer[275:295] = [-0.8 * (1 - (10 * (i / 19) ** 3 - 15 * (i / 19) ** 4 + 6 * (i / 19) ** 5)) for i in range(20)]
        theta = -steer * np.deg2rad(40.0)
        r_wb = _rot_z(theta)
        acc = np.einsum("nij,j->ni", np.transpose(r_wb, (0, 2, 1)), np.array([GRAVITY, 0.0, 0.0]))
        r_rel = np.transpose(r_wb[:-1], (0, 2, 1)) @ r_wb[1:]
        omega = np.zeros((n, 3))
        omega[:-1, 2] = (r_rel[:, 1, 0] - r_rel[:, 0, 1]) / (2.0 * dt)
        omega[-1] = omega[-2]
        imu = np.hstack([omega, acc]).astype(np.float32)

        pred = TFLiteMotionPredictor()
        preds = {i: pred.predict_smooth(imu[i - 100 : i], timestamp=i * dt)[0] for i in range(100, n, 2)}
        # At t=2.90s (150ms into 200ms snap-back), PD velocity lead has already centered steering cleanly
        self.assertLess(abs(preds[290]), 0.10)
        # Right as snap-back finishes (t=2.94s), steering is within 0.06 of center and inside mapper deadzone by t=2.98s
        self.assertLess(abs(preds[294]), 0.06)
        self.assertLessEqual(abs(preds[298]), 0.025)
        self.assertLessEqual(abs(preds[304]), 0.015)
        self.assertEqual(preds[310], 0.0)

    def test_pd_counter_steer_cancels_before_zero_crossing(self) -> None:
        import numpy as np
        from edge_node.motion_inference.predictor import TFLiteMotionPredictor
        from ml.data_generation.physics_simulator import GRAVITY, _rot_z

        dt = 0.01
        n = 320
        steer = np.zeros(n)
        steer[100:130] = [-0.75 * (10 * (i / 29) ** 3 - 15 * (i / 29) ** 4 + 6 * (i / 29) ** 5) for i in range(30)]
        steer[130:220] = -0.75
        # Rotate right from -0.75 back to -0.30 (never crossing 0 deg)
        steer[220:245] = [-0.75 + 0.45 * (10 * (i / 24) ** 3 - 15 * (i / 24) ** 4 + 6 * (i / 24) ** 5) for i in range(25)]
        steer[245:] = -0.30
        theta = -steer * np.deg2rad(32.0)
        r_wb = _rot_z(theta)
        acc = np.einsum("nij,j->ni", np.transpose(r_wb, (0, 2, 1)), np.array([GRAVITY, 0.0, 0.0]))
        r_rel = np.transpose(r_wb[:-1], (0, 2, 1)) @ r_wb[1:]
        omega = np.zeros((n, 3))
        omega[:-1, 2] = (r_rel[:, 1, 0] - r_rel[:, 0, 1]) / (2.0 * dt)
        omega[-1] = omega[-2]
        imu = np.hstack([omega, acc]).astype(np.float32)

        pred = TFLiteMotionPredictor()
        raw_ang, pd_out = {}, {}
        for i in range(100, n, 2):
            raw_ang[i] = pred.predict_raw_pd(imu[i - 100 : i])[0]
            pd_out[i] = pred.predict_smooth(imu[i - 100 : i], timestamp=i * dt)[0]

        # While actively rotating right at t=2.34s (phone still at -0.49 left), PD cancels left much faster than raw angle
        self.assertGreater(pd_out[234], raw_ang[234] + 0.15)
        self.assertLessEqual(pd_out[234], 0.0)
        # Once hands stop at -0.30, PD settles smoothly back to the held left angle (zero drift)
        self.assertLess(pd_out[270], -0.18)
        self.assertGreater(pd_out[270], -0.35)

    def test_micro_adjustment_sensitivity_and_neutral_stability(self) -> None:
        import numpy as np
        from edge_node.motion_inference.predictor import TFLiteMotionPredictor
        from ml.data_generation.physics_simulator import GRAVITY, _rot_z

        pred = TFLiteMotionPredictor()

        def eval_deg(deg: float) -> float:
            pred.reset_filters()
            theta = np.full(100, np.deg2rad(deg))
            r_wb = _rot_z(theta)
            acc = np.einsum("nij,j->ni", np.transpose(r_wb, (0, 2, 1)), np.array([GRAVITY, 0.0, 0.0]))
            imu = np.hstack([np.zeros((100, 3)), acc]).astype(np.float32)
            return pred.predict_smooth(imu, timestamp=1.0)[0]

        # 0 deg and 2 deg tremor stay dead-center
        self.assertEqual(eval_deg(0.0), 0.0)
        self.assertEqual(eval_deg(2.0), 0.0)
        # 5 deg micro-adjustment registers cleanly in both directions without jumping to full lock
        left_5 = eval_deg(5.0)
        right_5 = eval_deg(-5.0)
        self.assertLess(left_5, -0.05)
        self.assertGreater(left_5, -0.30)
        self.assertGreater(right_5, 0.05)
        self.assertLess(right_5, 0.30)
        # Monotonic progression from 5 deg -> 15 deg -> 30 deg
        self.assertLess(eval_deg(15.0), left_5)
        self.assertLess(eval_deg(30.0), eval_deg(15.0))

    def test_multiprocess_e2e_replay(self) -> None:
        edge_port = _free_udp_port()
        dest_port = _free_udp_port()

        dest_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "destination.main",
                "--listen-port",
                str(dest_port),
                "--dry-run",
                "--rate-hz",
                "50",
            ],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        edge_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "edge_node.main",
                "--listen-port",
                str(edge_port),
                "--dest-port",
                str(dest_port),
                "--rate-hz",
                "50",
            ],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        edge_lines: list[str] = []
        dest_lines: list[str] = []
        try:
            dest_lines.extend(_wait_for_line(dest_proc, "Destination listening on", timeout_s=15.0))
            edge_lines.extend(_wait_for_line(edge_proc, "EdgeNode listening on", timeout_s=25.0))

            cfg = SensorClientConfig(edge_host="127.0.0.1", edge_port=edge_port)
            csv_files = sorted(REAL_DIR.glob("*.csv"))
            neu_csv = next(f for f in csv_files if f.name.startswith("neutral_"))
            left_pull_csv = next(f for f in csv_files if f.name.startswith("left_pull_"))

            # 1. Replay neutral clip at 4x speed to calibrate edge_node
            replay_csv(neu_csv, cfg, realtime=True, speed=4.0)
            time.sleep(0.7)  # >0.5s gap triggers clean session restart on next clip

            # 2. Replay left_pull clip at 4x speed -> should trigger ['A', 'S']
            replay_csv(left_pull_csv, cfg, realtime=True, speed=4.0)
            time.sleep(0.4)
        finally:
            edge_proc.terminate()
            dest_proc.terminate()
            edge_rest, _ = edge_proc.communicate(timeout=5)
            dest_rest, _ = dest_proc.communicate(timeout=5)
            edge_lines.append(edge_rest)
            dest_lines.append(dest_rest)

        edge_out = "".join(edge_lines)
        dest_out = "".join(dest_lines)
        self.assertIn("Startup neutral calibration complete.", edge_out)
        self.assertIn("[active", edge_out)
        self.assertIn("held=['A', 'S']", dest_out)


if __name__ == "__main__":
    unittest.main()
