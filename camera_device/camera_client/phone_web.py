"""Local HTTP/HTTPS + WebSocket server for Smartphone 2 browser camera landmarks."""

from __future__ import annotations

import asyncio
import json
import ssl
import threading
import time
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import websockets.asyncio.server as ws_server

from camera_device.camera_client.user_dataset import UserLandmarkRecorder
from shared.config import DEFAULT_CAMERA_HTTP_PORT, DEFAULT_CAMERA_WS_PORT, PROJECT_ROOT, STATIC_GESTURES
from shared.messages import HandLandmarkFrameMessage

WEB_DIR = PROJECT_ROOT / "camera_device" / "camera_client" / "web"


def build_pairing_url(
    lan_ip: str,
    http_port: int = DEFAULT_CAMERA_HTTP_PORT,
    ws_port: int = DEFAULT_CAMERA_WS_PORT,
    use_tls: bool = False,
) -> str:
    """Build the Smartphone 2 browser pairing URL with explicit WebSocket endpoint."""
    http_scheme = "https" if use_tls else "http"
    ws_scheme = "wss" if use_tls else "ws"
    return f"{http_scheme}://{lan_ip}:{http_port}/?ws={ws_scheme}://{lan_ip}:{ws_port}"


class _QuietWebHandler(SimpleHTTPRequestHandler):
    """Serves the Smartphone 2 capture page and /health endpoint without noisy stdout logs."""

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] == "/health":
            body = json.dumps({"status": "ok", "service": "edgeracer-camera-web"}).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.split("?", 1)[0] == "/":
            self.path = "/index.html"
        super().do_GET()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class PhoneWebLandmarkServer:
    """Serves the Smartphone 2 browser page and receives compact landmark batches over WebSocket."""

    def __init__(
        self,
        on_frame: Callable[[HandLandmarkFrameMessage], None],
        http_host: str = "0.0.0.0",
        http_port: int = DEFAULT_CAMERA_HTTP_PORT,
        ws_port: int = DEFAULT_CAMERA_WS_PORT,
        use_tls: bool = False,
        cert_path: Path | None = None,
        key_path: Path | None = None,
        web_dir: Path = WEB_DIR,
    ) -> None:
        self.on_frame = on_frame
        self.user_recorder = UserLandmarkRecorder()
        self.http_host = http_host
        self.http_port = http_port
        self.ws_port = ws_port
        self.use_tls = use_tls
        self.cert_path = cert_path
        self.key_path = key_path
        self.web_dir = web_dir

        self._ssl_ctx: ssl.SSLContext | None = None
        if use_tls:
            if cert_path is None or key_path is None or not Path(cert_path).exists() or not Path(key_path).exists():
                raise FileNotFoundError("TLS enabled but cert_path/key_path do not exist")
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
            self._ssl_ctx = ctx

        self._httpd: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._ws_thread: threading.Thread | None = None
        self._ws_loop: asyncio.AbstractEventLoop | None = None
        self._ws_stop_event: asyncio.Event | None = None
        self._ws_ready = threading.Event()

        self.bound_http_port: int = http_port
        self.bound_ws_port: int = ws_port

        self._lock = threading.Lock()
        self._connected_clients: int = 0
        self._frames_received: int = 0
        self._frames_rejected: int = 0
        self._last_frame_monotonic: float = 0.0
        self._last_sequence: int = -1
        self._last_device_id: str | None = None
        self._client_status: str = "waiting"
        self._client_detail: str = ""
        self._user_samples_saved: int = self.user_recorder.samples_saved

    def start(self) -> None:
        if self._httpd is not None:
            return
        handler = partial(_QuietWebHandler, directory=str(self.web_dir))
        self._httpd = ThreadingHTTPServer((self.http_host, self.http_port), handler)
        if self._ssl_ctx is not None:
            self._httpd.socket = self._ssl_ctx.wrap_socket(self._httpd.socket, server_side=True)
        self.bound_http_port = int(self._httpd.server_address[1])
        self._http_thread = threading.Thread(target=self._httpd.serve_forever, daemon=True, name="cam-http")
        self._http_thread.start()

        self._ws_ready.clear()
        self._ws_thread = threading.Thread(target=self._run_ws_loop, daemon=True, name="cam-ws")
        self._ws_thread.start()
        if not self._ws_ready.wait(timeout=5.0):
            self.stop()
            raise RuntimeError("WebSocket server failed to start in time")

    def stop(self) -> None:
        if self._ws_loop is not None and self._ws_stop_event is not None:
            self._ws_loop.call_soon_threadsafe(self._ws_stop_event.set)
        if self._ws_thread is not None:
            self._ws_thread.join(timeout=3.0)
            self._ws_thread = None
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._http_thread is not None:
            self._http_thread.join(timeout=2.0)
            self._http_thread = None

    def _run_ws_loop(self) -> None:
        asyncio.run(self._ws_main())

    async def _ws_main(self) -> None:
        self._ws_loop = asyncio.get_running_loop()
        self._ws_stop_event = asyncio.Event()
        async with ws_server.serve(
            self._handle_ws_client,
            self.http_host,
            self.ws_port,
            ssl=self._ssl_ctx,
        ) as server:
            sockets = server.sockets
            if sockets:
                self.bound_ws_port = int(sockets[0].getsockname()[1])
            self._ws_ready.set()
            await self._ws_stop_event.wait()

    async def _handle_ws_client(self, websocket: ws_server.ServerConnection) -> None:
        with self._lock:
            self._connected_clients += 1
            if self._client_status == "waiting":
                self._client_status = "connected"
        try:
            async for raw in websocket:
                self.ingest_ws_payload(raw)
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            with self._lock:
                self._connected_clients = max(0, self._connected_clients - 1)
                if self._connected_clients == 0 and self._client_status not in ("permission_denied",):
                    self._client_status = "disconnected"

    def ingest_ws_payload(self, raw: str | bytes) -> int:
        """Validate and forward one WebSocket JSON message (single frame, batch, or status)."""
        try:
            data = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            with self._lock:
                self._frames_rejected += 1
            return 0

        if not isinstance(data, dict):
            with self._lock:
                self._frames_rejected += 1
            return 0

        msg_type = data.get("type")
        if msg_type == "client_status":
            with self._lock:
                self._client_status = str(data.get("status", "unknown"))
                self._client_detail = str(data.get("detail", ""))
            return 0

        # Recording is an explicit browser button action. Only pose landmarks and
        # labels are stored; frames/images are never written to disk.
        if msg_type == "capture_labeled_sample":
            label = data.get("label")
            frame_data = data.get("frame")
            if label not in STATIC_GESTURES or not isinstance(frame_data, dict):
                with self._lock:
                    self._frames_rejected += 1
                return 0
            normalized = dict(frame_data)
            normalized.setdefault("source", "phone-web")
            try:
                frame = HandLandmarkFrameMessage.from_dict(normalized)
                saved_total = self.user_recorder.save(frame, label)
            except ValueError as exc:
                with self._lock:
                    self._frames_rejected += 1
                    self._client_detail = str(exc)
                return 0
            with self._lock:
                self._client_status = "recording"
                self._user_samples_saved = saved_total
                self._client_detail = f"Saved {saved_total} right-hand {label} samples"
            return 0

        items = data.get("frames") if msg_type == "hand_landmarks_batch" else [data]
        if not isinstance(items, list):
            with self._lock:
                self._frames_rejected += 1
            return 0

        accepted = 0
        for item in items:
            if not isinstance(item, dict):
                with self._lock:
                    self._frames_rejected += 1
                continue
            normalized_item = dict(item)
            normalized_item.setdefault("source", "phone-web")
            if normalized_item["source"] not in ("phone-web", "synthetic"):
                normalized_item["source"] = "phone-web"
            try:
                frame = HandLandmarkFrameMessage.from_dict(normalized_item)
            except ValueError:
                with self._lock:
                    self._frames_rejected += 1
                continue

            now = time.monotonic()
            with self._lock:
                gap_s = (now - self._last_frame_monotonic) if self._last_frame_monotonic > 0.0 else float("inf")
                is_restart = (
                    frame.sequence <= self._last_sequence
                    and frame.sequence <= 5
                    and (gap_s > 0.5 or frame.device_id != self._last_device_id)
                )
                if is_restart:
                    self._last_sequence = -1
                elif frame.sequence <= self._last_sequence:
                    self._frames_rejected += 1
                    continue
                self._last_sequence = frame.sequence
                self._last_device_id = frame.device_id
                self._last_frame_monotonic = now
                self._frames_received += 1
                self._client_status = "active"
            self.on_frame(frame)
            accepted += 1
        return accepted

    @property
    def stats(self) -> dict[str, Any]:
        with self._lock:
            age_s = (
                time.monotonic() - self._last_frame_monotonic
                if self._last_frame_monotonic > 0.0
                else float("inf")
            )
            return {
                "connected_clients": self._connected_clients,
                "frames_received": self._frames_received,
                "frames_rejected": self._frames_rejected,
                "frame_age_s": age_s,
                "client_status": self._client_status,
                "client_detail": self._client_detail,
                "user_samples_saved": self._user_samples_saved,
            }

    def __enter__(self) -> PhoneWebLandmarkServer:
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.stop()
