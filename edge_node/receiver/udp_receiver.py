"""UDP receiver for MotionBatchMessage packets with sequence and freshness tracking."""

from __future__ import annotations

import socket
import threading
import time
from collections import deque

from shared.messages import MotionBatchMessage, MotionSample


class MotionUdpReceiver:
    """Receives MotionBatchMessage packets over UDP and buffers aligned samples."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5555, max_samples: int = 1000) -> None:
        self.host = host
        self.port = port
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((host, port))
        self._sock.settimeout(0.1)
        self.bound_port: int = self._sock.getsockname()[1]

        self._lock = threading.Lock()
        self._samples: deque[MotionSample] = deque(maxlen=max_samples)
        self._last_sequence: int = -1
        self._last_device_id: str | None = None
        self._last_received_monotonic: float = 0.0
        self._packets_received: int = 0
        self._packets_rejected: int = 0
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="edge-motion-rx")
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
        """Parse and validate one UDP datagram; returns True if accepted."""
        try:
            msg = MotionBatchMessage.from_json(raw)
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
                self._samples.clear()
                self._last_sequence = -1
            elif msg.sequence <= self._last_sequence:
                self._packets_rejected += 1
                return False
            self._last_sequence = msg.sequence
            self._last_device_id = msg.device_id
            self._last_received_monotonic = now
            self._packets_received += 1
            self._samples.extend(msg.samples)
        return True

    def snapshot(self, n_samples: int) -> tuple[list[MotionSample], float]:
        """Return up to the latest ``n_samples`` and the age in seconds since last packet."""
        with self._lock:
            age = (
                time.monotonic() - self._last_received_monotonic
                if self._last_received_monotonic > 0.0
                else float("inf")
            )
            if len(self._samples) < n_samples:
                return list(self._samples), age
            items = list(self._samples)[-n_samples:]
            return items, age

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "packets_received": self._packets_received,
                "packets_rejected": self._packets_rejected,
                "buffered_samples": len(self._samples),
            }
