"""Step 7.5 & 7.6 E2E tests: VisionUdpReceiver, multimodal 4-process UDP pipeline, and phone-web -> edge integration."""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import time
import unittest

import websockets

from camera_device.camera_client.camera_config import CameraClientConfig
from camera_device.camera_client.phone_web import PhoneWebLandmarkServer
from camera_device.camera_client.sender import VisionUdpSender, replay_synthetic_landmarks
from edge_node.control_state.state_manager import ControllerMode, ControllerStateManager
from edge_node.fusion.fuser import fuse_modalities
from edge_node.monitoring.dashboard import TelemetryUdpListener
from edge_node.receiver.vision_receiver import VisionUdpReceiver
from edge_node.vision_inference.gesture_engine import VisionGestureEngine
from edge_node.vision_inference.stub import VisionState
from iot_device.sensor_client.sender import replay_csv
from iot_device.sensor_client.sensor_config import SensorClientConfig
from ml.data_generation.vision_simulator import generate_static_session
from shared.config import PROJECT_ROOT
from shared.messages import HandLandmarkFrameMessage, VisionEventMessage

REAL_DIR = PROJECT_ROOT / "ml" / "datasets" / "raw" / "real"


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_line(proc: subprocess.Popen[str], needle: str, timeout_s: float = 25.0) -> list[str]:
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


class TestVisionE2E(unittest.TestCase):
    def test_vision_udp_receiver_validation_restart_and_status(self) -> None:
        rx = VisionUdpReceiver("127.0.0.1", 0)
        try:
            status, _, _ = rx.status(stale_timeout_s=0.2)
            self.assertEqual(status, "waiting")

            self.assertFalse(rx.ingest_bytes(b"{bad"))
            ev = VisionEventMessage("cam-1", 10, time.time(), "OPEN_PALM", 0.95)
            self.assertTrue(rx.ingest_bytes(ev.to_json().encode("utf-8")))
            # Out-of-order rejected
            ev_old = VisionEventMessage("cam-1", 9, time.time(), "NONE", 0.95)
            self.assertFalse(rx.ingest_bytes(ev_old.to_json().encode("utf-8")))
            self.assertEqual(len(rx.drain_frames()), 1)

            # Session restart with new device_id accepted
            frames = generate_static_session(1, "THUMBS_UP", n_frames=2, seed=3)
            self.assertTrue(rx.ingest_bytes(frames[0][0].to_json().encode("utf-8")))
            drained = rx.drain_frames()
            self.assertEqual(len(drained), 1)
            self.assertIsInstance(drained[0], HandLandmarkFrameMessage)

            status, _, src = rx.status(stale_timeout_s=0.2)
            self.assertEqual(status, "active")
            self.assertEqual(src, "synthetic")

            time.sleep(0.25)
            status, _, _ = rx.status(stale_timeout_s=0.2)
            self.assertEqual(status, "stale")
        finally:
            rx.stop()

    def test_phone_web_to_edge_udp_pipeline(self) -> None:
        edge_vis_port = _free_udp_port()
        rx = VisionUdpReceiver("127.0.0.1", edge_vis_port)
        rx.start()
        engine = VisionGestureEngine()
        sm = ControllerStateManager(require_vision=True)
        sm.on_calibration_complete()

        try:
            open_frames = [m for m, _ in generate_static_session(1, "OPEN_PALM", n_frames=6, seed=21, source="phone-web")]
            # Game actions are deliberately right-hand only, so make this gesture's
            # handedness explicit instead of relying on the simulator's random default.
            left_thumbs_frames = [
                m
                for m, _ in generate_static_session(
                    2, "THUMBS_UP", n_frames=6, seed=22, handedness="Left", source="phone-web"
                )
            ]
            thumbs_frames = [
                m
                for m, _ in generate_static_session(
                    3, "THUMBS_UP", n_frames=6, seed=23, handedness="Right", source="phone-web"
                )
            ]

            async def _send_ws(ws_port: int) -> None:
                async with websockets.connect(f"ws://127.0.0.1:{ws_port}") as ws:
                    await ws.send(json.dumps({"type": "hand_landmarks_batch", "frames": [f.to_dict() for f in open_frames]}))
                    await asyncio.sleep(0.05)
                    # Left-hand actions must be ignored even after right-hand activation.
                    await ws.send(json.dumps({"type": "hand_landmarks_batch", "frames": [f.to_dict() for f in left_thumbs_frames]}))
                    await asyncio.sleep(0.05)
                    await ws.send(json.dumps({"type": "hand_landmarks_batch", "frames": [f.to_dict() for f in thumbs_frames]}))
                    await asyncio.sleep(0.05)

            with VisionUdpSender("127.0.0.1", edge_vis_port, "phone-web") as udp_tx:
                with PhoneWebLandmarkServer(on_frame=udp_tx.send_landmark_frame, http_host="127.0.0.1", http_port=0, ws_port=0) as srv:
                    asyncio.run(_send_ws(srv.bound_ws_port))
                    time.sleep(0.08)

            pkts = rx.drain_frames()
            self.assertEqual(len(pkts), 18)
            nitro_fired = False
            for pkt in pkts:
                assert isinstance(pkt, HandLandmarkFrameMessage)
                dec = engine.process_landmark_frame(pkt, controller_active=(sm.mode == ControllerMode.ACTIVE))
                vs = VisionState(
                    gesture=dec.debounced_gesture,
                    confidence=dec.confidence,
                    activate_event=dec.activate_event,
                    deactivate_event=dec.deactivate_event,
                    nitro_event=dec.nitro_event,
                    drift_event=dec.drift_event,
                    use_edge_events=True,
                )
                ctrl = fuse_modalities(sm, pkt.timestamp, 0.01, True, True, -0.4, 0.6, vision=vs)
                if ctrl.nitro:
                    nitro_fired = True
            self.assertEqual(sm.mode, ControllerMode.ACTIVE)
            self.assertTrue(nitro_fired)
            # The explicit left-hand thumbs-up batch is ignored; Nitro only fires
            # after the right-hand batch arrives.
        finally:
            rx.stop()

    def test_multiprocess_multimodal_e2e_with_synthetic_vision(self) -> None:
        edge_motion_port = _free_udp_port()
        edge_vision_port = _free_udp_port()
        dest_port = _free_udp_port()
        mon_port = _free_udp_port()

        listener = TelemetryUdpListener("127.0.0.1", mon_port, stale_s=1.5)
        listener.start()

        dest_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "destination.main",
                "--listen-port",
                str(dest_port),
                "--dry-run",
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
                str(edge_motion_port),
                "--vision-port",
                str(edge_vision_port),
                "--dest-port",
                str(dest_port),
                "--monitor-port",
                str(mon_port),
                "--rate-hz",
                "50",
                "--require-vision",
                "--vision-stale-timeout",
                "5.0",
                "--quiet",
            ],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        try:
            _wait_for_line(dest_proc, "Destination listening on", timeout_s=15.0)
            _wait_for_line(edge_proc, "EdgeNode listening on", timeout_s=25.0)

            csv_files = sorted(REAL_DIR.glob("*.csv"))
            neu_csv = next(f for f in csv_files if f.name.startswith("neutral_"))
            left_pull_csv = next(f for f in csv_files if f.name.startswith("left_pull_"))
            motion_cfg = SensorClientConfig(edge_host="127.0.0.1", edge_port=edge_motion_port)
            cam_cfg = CameraClientConfig(source="synthetic", edge_host="127.0.0.1", edge_port=edge_vision_port, target_fps=30.0)

            # 1. Calibrate motion -> stays INACTIVE because --require-vision is enabled
            replay_csv(neu_csv, motion_cfg, realtime=True, speed=5.0)
            time.sleep(0.65)  # >0.5s gap triggers clean session restart on next motion clip
            tel_cal, stale = listener.snapshot()
            self.assertFalse(stale)
            self.assertEqual(tel_cal.mode, "inactive")

            # 2. Stream synthetic continuous vision session while streaming left_pull motion
            import threading

            motion_thread = threading.Thread(
                target=lambda: replay_csv(left_pull_csv, motion_cfg, realtime=True, speed=1.0),
                daemon=True,
            )
            motion_thread.start()
            # Stream enough motion samples to keep the edge node's control loop live
            # for the full vision session, and keep vision below its stale timeout.
            sent_vis = replay_synthetic_landmarks(cam_cfg, realtime=True, speed=1.0, seed=100)
            self.assertGreater(sent_vis, 100)
            time.sleep(0.25)

            # Inspect the final vision telemetry before the longer motion clip ends;
            # otherwise the camera naturally becomes stale while motion replay continues.
            tel_end, stale_end = listener.snapshot()
            self.assertFalse(stale_end)
            # Continuous session ends with the index-finger POINTING_UP pose -> inactive, and detected 1 SWIRL
            self.assertEqual(tel_end.mode, "inactive")
            self.assertGreaterEqual(
                tel_end.swirl_count, 1,
                msg=f"SWIRL was not detected: gesture={tel_end.vision_gesture}, "
                    f"vision_packets_rx={tel_end.vision_packets_rx}, status={tel_end.vision_status}",
            )
            self.assertEqual(tel_end.last_swirl_dir, "CW")
            self.assertGreater(tel_end.vision_packets_rx, 100)

            motion_thread.join(timeout=10.0)
            # Verify destination saw active steering+brake during the run and released keys on POINTING_UP
            dest_proc.terminate()
            dest_out, _ = dest_proc.communicate(timeout=5)
            self.assertIn("held=['A', 'S']", dest_out)
            self.assertIn("held=[] reason=inactive", dest_out)
        finally:
            if dest_proc.poll() is None:
                dest_proc.terminate()
                dest_proc.communicate(timeout=5)
            if edge_proc.poll() is None:
                edge_proc.terminate()
                edge_proc.communicate(timeout=5)
            listener.stop()

    def test_camera_gestures_and_stale_monitoring_do_not_perturb_motion(self) -> None:
        sm_motion_only = ControllerStateManager(auto_activate=True, require_vision=False)
        sm_multimodal = ControllerStateManager(auto_activate=True, require_vision=False)
        sm_motion_only.on_calibration_complete()
        sm_multimodal.on_calibration_complete()

        gestures = ("NONE", "THUMBS_UP", "PEACE_SIGN", "SWIRL", "NONE")
        for idx, g in enumerate(gestures):
            steer_in = -0.62 + idx * 0.25
            long_in = 0.85 - idx * 0.30
            t = 100.0 + idx * 0.02
            c_motion = fuse_modalities(sm_motion_only, t, 0.01, True, True, steer_in, long_in, vision=None)
            vs = VisionState(
                gesture=g,
                confidence=0.95,
                nitro_event=(g == "THUMBS_UP"),
                drift_event=(g == "PEACE_SIGN"),
                use_edge_events=True,
            )
            c_multi = fuse_modalities(
                sm_multimodal,
                t,
                0.01,
                True,
                True,
                steer_in,
                long_in,
                vision=vs,
                vision_stale=(g == "NONE" and idx == 4),
            )
            self.assertTrue(c_multi.controller_active)
            self.assertAlmostEqual(c_multi.steering, c_motion.steering)
            self.assertAlmostEqual(c_multi.longitudinal, c_motion.longitudinal)


if __name__ == "__main__":
    unittest.main()
