"""Step 7.6 tests: Smartphone 2 browser camera HTTP/WebSocket server, permission denial, reconnect, and LAN path."""

from __future__ import annotations

import asyncio
import json
import time
import unittest
import urllib.request

import websockets

from camera_device.camera_client.phone_web import PhoneWebLandmarkServer, build_pairing_url
from ml.data_generation.vision_simulator import generate_static_session
from shared.messages import HandLandmarkFrameMessage


class TestPhoneWebCamera(unittest.TestCase):
    def test_pairing_url_and_http_page_load(self) -> None:
        url = build_pairing_url("192.168.1.10", 8443, 8765, use_tls=True)
        self.assertEqual(url, "https://192.168.1.10:8443/?ws=wss://192.168.1.10:8765")

        received: list[HandLandmarkFrameMessage] = []
        with PhoneWebLandmarkServer(on_frame=received.append, http_host="127.0.0.1", http_port=0, ws_port=0) as srv:
            with urllib.request.urlopen(f"http://127.0.0.1:{srv.bound_http_port}/", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("EdgeRacer", html)
                self.assertIn("getUserMedia", html)
                self.assertIn("sendSyntheticSwirl", html)
                self.assertIn("hand_landmarks_batch", html)
                self.assertNotIn("toDataURL", html)
            with urllib.request.urlopen(f"http://127.0.0.1:{srv.bound_http_port}/health", timeout=3.0) as resp:
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

    def test_websocket_landmarks_permission_denied_and_reconnect(self) -> None:
        received: list[HandLandmarkFrameMessage] = []
        frames = [m for m, _ in generate_static_session(1, "OPEN_PALM", n_frames=4, seed=11, source="phone-web")]

        async def _exercise(ws_port: int) -> None:
            uri = f"ws://127.0.0.1:{ws_port}"
            # 1. Connect, report permission denied, then disconnect
            async with websockets.connect(uri) as ws:
                await ws.send(json.dumps({"type": "client_status", "status": "permission_denied", "detail": "NotAllowedError"}))
                await asyncio.sleep(0.05)

            # 2. Reconnect and send a batch of valid landmarks + one malformed frame
            async with websockets.connect(uri) as ws:
                batch_payload = {
                    "type": "hand_landmarks_batch",
                    "frames": [f.to_dict() for f in frames] + [{"type": "hand_landmarks", "device_id": "bad", "sequence": -1}],
                }
                await ws.send(json.dumps(batch_payload))
                await asyncio.sleep(0.05)

            # 3. Reconnect again with restarted sequence=1 (session restart recovery)
            restarted = HandLandmarkFrameMessage(
                device_id="phone-web-restarted",
                sequence=1,
                timestamp=frames[0].timestamp + 5.0,
                source="phone-web",
                hand_present=True,
                handedness="Right",
                detector_confidence=0.95,
                landmarks=frames[0].landmarks,
            )
            async with websockets.connect(uri) as ws:
                await ws.send(restarted.to_json())
                await asyncio.sleep(0.05)

        with PhoneWebLandmarkServer(on_frame=received.append, http_host="127.0.0.1", http_port=0, ws_port=0) as srv:
            asyncio.run(_exercise(srv.bound_ws_port))
            stats = srv.stats
            self.assertEqual(stats["frames_received"], 5)
            self.assertEqual(stats["frames_rejected"], 1)
            self.assertEqual(len(received), 5)
            self.assertEqual(received[-1].device_id, "phone-web-restarted")
            time.sleep(0.12)
            self.assertGreaterEqual(srv.stats["frame_age_s"], 0.10)


if __name__ == "__main__":
    unittest.main()
