"""Lightweight runtime telemetry and resource monitoring for edge_node."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
import sys
import time
from dataclasses import asdict, dataclass, field

from shared.config import STATIC_GESTURES


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class ResourceMonitor:
    """Measures current process CPU % and RSS memory (MB) using OS APIs only."""

    def __init__(self) -> None:
        self._last_wall = time.monotonic()
        self._last_cpu = time.process_time()
        self._k32 = None
        if sys.platform == "win32":
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
            k32.K32GetProcessMemoryInfo.argtypes = (
                ctypes.wintypes.HANDLE,
                ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
                ctypes.wintypes.DWORD,
            )
            k32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
            self._k32 = k32

    def sample(self) -> tuple[float, float]:
        """Return ``(cpu_percent, memory_mb)``."""
        now_wall = time.monotonic()
        now_cpu = time.process_time()
        dt_wall = max(1e-6, now_wall - self._last_wall)
        cpu_pct = max(0.0, ((now_cpu - self._last_cpu) / dt_wall) * 100.0)
        self._last_wall = now_wall
        self._last_cpu = now_cpu

        mem_mb = 0.0
        if self._k32 is not None:
            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            handle = self._k32.GetCurrentProcess()
            if self._k32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                mem_mb = counters.WorkingSetSize / (1024.0 * 1024.0)
        return round(cpu_pct, 1), round(mem_mb, 1)


def _default_vision_probs() -> dict[str, float]:
    return {g: 0.0 for g in STATIC_GESTURES}


@dataclass
class EdgeTelemetry:
    loop_hz: float = 0.0
    inference_ms: float = 0.0
    mode: str = "calibrating"
    steering: float = 0.0
    longitudinal: float = 0.0
    packets_received: int = 0
    packets_rejected: int = 0
    cpu_percent: float = 0.0
    memory_mb: float = 0.0
    gyro: tuple[float, float, float] = (0.0, 0.0, 0.0)
    accel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    timestamp: float = 0.0
    # Step 7 vision telemetry
    vision_status: str = "waiting"
    vision_source: str = "none"
    hand_present: bool = False
    vision_gesture: str = "NONE"
    vision_confidence: float = 0.0
    vision_probs: dict[str, float] = field(default_factory=_default_vision_probs)
    nitro_active: bool = False
    drift_active: bool = False
    swirl_count: int = 0
    last_swirl_dir: str = ""
    vision_age_ms: float = 0.0
    vision_packets_rx: int = 0
    vision_packets_drop: int = 0

    def format_line(self) -> str:
        return (
            f"[{self.mode:17s}] steer={self.steering:+.3f} long={self.longitudinal:+.3f} "
            f"| vis={self.vision_status}:{self.vision_gesture}({self.vision_confidence:.2f}) "
            f"| inf={self.inference_ms:.3f}ms loop={self.loop_hz:.1f}Hz "
            f"| rx={self.packets_received} drop={self.packets_rejected} "
            f"| cpu={self.cpu_percent:.1f}% ram={self.memory_mb:.1f}MB"
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str | bytes) -> EdgeTelemetry:
        try:
            data = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid telemetry JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("Telemetry payload must be a JSON object")
        raw_probs = data.get("vision_probs")
        probs = _default_vision_probs()
        if isinstance(raw_probs, dict):
            for g in STATIC_GESTURES:
                if g in raw_probs:
                    probs[g] = float(raw_probs[g])
        return cls(
            loop_hz=float(data.get("loop_hz", 0.0)),
            inference_ms=float(data.get("inference_ms", 0.0)),
            mode=str(data.get("mode", "calibrating")),
            steering=float(data.get("steering", 0.0)),
            longitudinal=float(data.get("longitudinal", 0.0)),
            packets_received=int(data.get("packets_received", 0)),
            packets_rejected=int(data.get("packets_rejected", 0)),
            cpu_percent=float(data.get("cpu_percent", 0.0)),
            memory_mb=float(data.get("memory_mb", 0.0)),
            gyro=tuple(float(v) for v in data.get("gyro", (0.0, 0.0, 0.0))),
            accel=tuple(float(v) for v in data.get("accel", (0.0, 0.0, 0.0))),
            timestamp=float(data.get("timestamp", 0.0)),
            vision_status=str(data.get("vision_status", "waiting")),
            vision_source=str(data.get("vision_source", "none")),
            hand_present=bool(data.get("hand_present", False)),
            vision_gesture=str(data.get("vision_gesture", "NONE")),
            vision_confidence=float(data.get("vision_confidence", 0.0)),
            vision_probs=probs,
            nitro_active=bool(data.get("nitro_active", False)),
            drift_active=bool(data.get("drift_active", False)),
            swirl_count=int(data.get("swirl_count", 0)),
            last_swirl_dir=str(data.get("last_swirl_dir", "")),
            vision_age_ms=float(data.get("vision_age_ms", 0.0)),
            vision_packets_rx=int(data.get("vision_packets_rx", 0)),
            vision_packets_drop=int(data.get("vision_packets_drop", 0)),
        )
