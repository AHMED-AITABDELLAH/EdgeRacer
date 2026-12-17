"""Lightweight runtime telemetry for edge_node."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EdgeTelemetry:
    loop_hz: float = 0.0
    inference_ms: float = 0.0
    mode: str = "calibrating"
    steering: float = 0.0
    longitudinal: float = 0.0
    packets_received: int = 0
    packets_rejected: int = 0

    def format_line(self) -> str:
        return (
            f"[{self.mode:17s}] steer={self.steering:+.3f} long={self.longitudinal:+.3f} "
            f"| inf={self.inference_ms:.3f}ms loop={self.loop_hz:.1f}Hz "
            f"| rx={self.packets_received} drop={self.packets_rejected}"
        )
