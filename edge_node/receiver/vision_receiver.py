"""UDP receiver for HandLandmarkFrameMessage and VisionEventMessage packets."""

from __future__ import annotations

import json
import socket
import threading
import time
from collections import deque

from shared.config import STALE_VISION_TIMEOUT_S
from shared.messages import HandLandmarkFrameMessage, VisionEventMessage

VisionPacket = HandLandmarkFrameMessage | VisionEventMessage


class VisionUdpReceiver:
    """Receives vision landmark frames or discrete gesture events over UDP."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5557, max_queue: int = 256) -> None:
        self.host = host
        self.port = port
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((host, port))
        self._sock.settimeout(0.1)
        self.bound_port: int = self._sock.getsockname()[1]

        self._lock = threading.Lock()
        self._queue: deque[VisionPacket] = deque(maxlen=max_queue)
        self._last_sequence: int = -1
        self._last_device_id: str | None = None
        self._last_source: str = "none"
        self._last_received_monotonic: float = 0.0
        self._packets_received: int = 0
        self._packets_rejected: int = 0
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="edge-vision-rx")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self._sock.close()

    def _loop(self) -> None:
        while self._running:
            try:
                raw, _ = self._sock.recvfrom(65535)
            except TimeoutError:
                continue
            except OSError:
                break
            self.ingest_bytes(raw)

    def ingest_bytes(self, raw: bytes) -> bool:
        """Parse and validate one UDP datagram (HandLandmarkFrameMessage or VisionEventMessage)."""
        try:
            data = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            with self._lock:
                self._packets_rejected += 1
            return False

        if not isinstance(data, dict):
            with self._lock:
                self._packets_rejected += 1
            return False

        msg_type = data.get("type")
        try:
            if msg_type == "vision_event" or ("gesture" in data and "landmarks" not in data):
                msg: VisionPacket = VisionEventMessage.from_dict(data)
                src = "event"
            else:
                msg = HandLandmarkFrameMessage.from_dict(data)
                src = msg.source
        except ValueError:
            with self._lock:
                self._packets_rejected += 1
            return False

        now = time.monotonic()
        with self._lock:
            gap_s = (now - self._last_received_monotonic) if self._last_received_monotonic > 0.0 else float("inf")
            is_session_restart = (
                msg.sequence <= self._last_sequence
                and msg.sequence <= 5
                and (gap_s > 0.5 or msg.device_id != self._last_device_id)
            )
            if is_session_restart:
                self._last_sequence = -1
            elif msg.sequence <= self._last_sequence:
                self._packets_rejected += 1
                return False

            self._last_sequence = msg.sequence
            self._last_device_id = msg.device_id
            self._last_source = src
            self._last_received_monotonic = now
            self._packets_received += 1
            self._queue.append(msg)
        return True

    def drain_frames(self) -> list[VisionPacket]:
        """Return and clear all queued vision packets in arrival order."""
        with self._lock:
            items = list(self._queue)
            self._queue.clear()
            return items

    def status(self, stale_timeout_s: float = STALE_VISION_TIMEOUT_S) -> tuple[str, float, str]:
        """Return ``(status, age_s, source)`` where status is waiting/active/stale/disconnected."""
        with self._lock:
            if self._last_received_monotonic <= 0.0:
                return "waiting", float("inf"), self._last_source
            age = time.monotonic() - self._last_received_monotonic
            if age > stale_timeout_s * 2.5:
                return "disconnected", age, self._last_source
            if age > stale_timeout_s:
                return "stale", age, self._last_source
            return "active", age, self._last_source

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "packets_received": self._packets_received,
                "packets_rejected": self._packets_rejected,
                "queued_frames": len(self._queue),
            }
