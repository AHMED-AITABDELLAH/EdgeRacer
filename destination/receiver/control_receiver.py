"""UDP receiver for ControlStateMessage with sequence and stale-timeout checks."""

from __future__ import annotations

import socket
import threading
import time

from shared.config import STALE_CONTROL_TIMEOUT_S
from shared.messages import ControlStateMessage


class ControlUdpReceiver:
    """Receives ControlStateMessage packets from edge_node."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5556,
        stale_timeout_s: float = STALE_CONTROL_TIMEOUT_S,
    ) -> None:
        self.host = host
        self.port = port
        self.stale_timeout_s = stale_timeout_s
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((host, port))
        self._sock.settimeout(0.1)
        self.bound_port: int = self._sock.getsockname()[1]

        self._lock = threading.Lock()
        self._latest: ControlStateMessage | None = None
        self._last_sequence: int = -1
        self._last_received_monotonic: float = 0.0
        self._packets_received: int = 0
        self._packets_rejected: int = 0
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="dest-ctrl-rx")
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
        try:
            msg = ControlStateMessage.from_json(raw)
        except ValueError:
            with self._lock:
                self._packets_rejected += 1
            return False

        now = time.monotonic()
        with self._lock:
            gap_s = (now - self._last_received_monotonic) if self._last_received_monotonic > 0.0 else float("inf")
            is_session_restart = msg.sequence <= self._last_sequence and msg.sequence <= 5 and gap_s > 0.5
            if is_session_restart:
                self._last_sequence = -1
            elif msg.sequence <= self._last_sequence:
                self._packets_rejected += 1
                return False
            self._last_sequence = msg.sequence
            self._latest = msg
            self._last_received_monotonic = now
            self._packets_received += 1
        return True

    def current_state(self) -> tuple[ControlStateMessage | None, bool]:
        """Return ``(latest_message, is_stale)``."""
        with self._lock:
            if self._latest is None:
                return None, True
            age = time.monotonic() - self._last_received_monotonic
            return self._latest, age > self.stale_timeout_s

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "packets_received": self._packets_received,
                "packets_rejected": self._packets_rejected,
            }
