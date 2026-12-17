"""Real-time Tkinter steering-wheel and telemetry dashboard for EdgeRacer."""

from __future__ import annotations

import argparse
import math
import socket
import threading
import time
import tkinter as tk

from edge_node.monitoring.metrics import EdgeTelemetry
from shared.config import DEFAULT_EDGE_HOST, DEFAULT_MONITOR_PORT


def wheel_angle_deg(steering: float, max_angle_deg: float = 135.0) -> float:
    """Convert normalized steering in ``[-1, 1]`` to visual wheel rotation in degrees."""
    clamped = max(-1.0, min(1.0, float(steering)))
    return clamped * max_angle_deg


class TelemetryUdpListener:
    """Non-blocking UDP listener for EdgeTelemetry snapshots."""

    def __init__(self, host: str = DEFAULT_EDGE_HOST, port: int = DEFAULT_MONITOR_PORT, stale_s: float = 0.6) -> None:
        self.stale_s = stale_s
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((host, port))
        self._sock.settimeout(0.1)
        self.bound_port: int = self._sock.getsockname()[1]
        self._lock = threading.Lock()
        self._latest: EdgeTelemetry | None = None
        self._last_rx: float = 0.0
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="monitor-rx")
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
            tel = EdgeTelemetry.from_json(raw)
        except ValueError:
            return False
        with self._lock:
            self._latest = tel
            self._last_rx = time.monotonic()
        return True

    def snapshot(self) -> tuple[EdgeTelemetry, bool]:
        with self._lock:
            if self._latest is None:
                return EdgeTelemetry(mode="waiting"), True
            is_stale = (time.monotonic() - self._last_rx) > self.stale_s
            if is_stale:
                return EdgeTelemetry(
                    mode="stale",
                    packets_received=self._latest.packets_received,
                    packets_rejected=self._latest.packets_rejected,
                ), True
            return self._latest, False


class SteeringDashboardApp:
    """Lightweight 30 FPS Tkinter dashboard showing live steering wheel, pedals, and edge metrics."""

    MODE_COLORS = {
        "active": "#16a34a",
        "calibrating": "#d97706",
        "inactive": "#64748b",
        "emergency_neutral": "#dc2626",
        "stale": "#dc2626",
        "waiting": "#475569",
    }

    def __init__(self, listener: TelemetryUdpListener) -> None:
        self.listener = listener
        self.root = tk.Tk()
        self.root.title("EdgeRacer — Live Steering & Edge Telemetry")
        self.root.configure(bg="#0f172a")
        self.root.geometry("640x460")
        self.root.resizable(False, False)

        self.mode_var = tk.StringVar(value="WAITING FOR EDGE NODE")
        self.steer_var = tk.StringVar(value="Steering: +0.000 (0.0°)")
        self.long_var = tk.StringVar(value="Longitudinal: +0.000")
        self.metrics_var = tk.StringVar(value="Inf: 0.00 ms | Loop: 0 Hz | CPU: 0.0% | RAM: 0.0 MB")
        self.imu_var = tk.StringVar(value="Gyro: (0.00, 0.00, 0.00) | Accel: (0.00, 0.00, 0.00)")

        self.mode_label = tk.Label(
            self.root, textvariable=self.mode_var, font=("Segoe UI", 13, "bold"),
            fg="white", bg="#475569", pady=6,
        )
        self.mode_label.pack(fill="x", padx=16, pady=(12, 8))

        self.canvas = tk.Canvas(self.root, width=608, height=280, bg="#1e293b", highlightthickness=0)
        self.canvas.pack(padx=16, pady=4)

        tk.Label(self.root, textvariable=self.steer_var, font=("Consolas", 11, "bold"), fg="#e2e8f0", bg="#0f172a").pack()
        tk.Label(self.root, textvariable=self.long_var, font=("Consolas", 11, "bold"), fg="#e2e8f0", bg="#0f172a").pack()
        tk.Label(self.root, textvariable=self.metrics_var, font=("Consolas", 10), fg="#94a3b8", bg="#0f172a").pack(pady=(4, 0))
        tk.Label(self.root, textvariable=self.imu_var, font=("Consolas", 9), fg="#64748b", bg="#0f172a").pack(pady=(2, 8))

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self) -> None:
        self.listener.stop()
        self.root.destroy()

    def _draw(self, tel: EdgeTelemetry) -> None:
        c = self.canvas
        c.delete("all")

        # Steering wheel center
        cx, cy, r = 210, 140, 95
        angle_deg = wheel_angle_deg(tel.steering)
        rad = math.radians(angle_deg)

        # Outer rim
        c.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#cbd5e1", width=12)
        c.create_oval(cx - 22, cy - 22, cx + 22, cy + 22, fill="#334155", outline="#94a3b8", width=2)

        # Spokes (left, right, bottom) rotated by wheel angle
        for base_deg in (180.0, 0.0, 90.0):
            a = math.radians(base_deg) + rad
            x2 = cx + (r - 8) * math.cos(a)
            y2 = cy + (r - 8) * math.sin(a)
            c.create_line(cx, cy, x2, y2, fill="#94a3b8", width=8)

        # Top center red stripe on wheel rim (rotates with wheel)
        top_a = math.radians(-90.0) + rad
        tx1 = cx + (r - 10) * math.cos(top_a)
        ty1 = cy + (r - 10) * math.sin(top_a)
        tx2 = cx + (r + 10) * math.cos(top_a)
        ty2 = cy + (r + 10) * math.sin(top_a)
        c.create_line(tx1, ty1, tx2, ty2, fill="#ef4444", width=6)

        # Fixed 12-o'clock reference tick
        c.create_polygon(cx - 6, cy - r - 18, cx + 6, cy - r - 18, cx, cy - r - 8, fill="#38bdf8")

        # Throttle / Brake vertical bar on right
        bx, by_mid, bw, bh = 470, 140, 44, 100
        c.create_rectangle(bx - bw // 2, by_mid - bh, bx + bw // 2, by_mid + bh, outline="#475569", width=2)
        c.create_line(bx - bw // 2 - 6, by_mid, bx + bw // 2 + 6, by_mid, fill="#94a3b8", width=2)
        c.create_text(bx, by_mid - bh - 14, text="ACCEL (W)", fill="#4ade80", font=("Segoe UI", 9, "bold"))
        c.create_text(bx, by_mid + bh + 14, text="BRAKE (S)", fill="#f87171", font=("Segoe UI", 9, "bold"))

        val = max(-1.0, min(1.0, tel.longitudinal))
        if val > 0.01:
            h = val * bh
            c.create_rectangle(bx - bw // 2 + 3, by_mid - h, bx + bw // 2 - 3, by_mid, fill="#22c55e", outline="")
        elif val < -0.01:
            h = abs(val) * bh
            c.create_rectangle(bx - bw // 2 + 3, by_mid, bx + bw // 2 - 3, by_mid + h, fill="#ef4444", outline="")

    def _tick(self) -> None:
        tel, _ = self.listener.snapshot()
        color = self.MODE_COLORS.get(tel.mode, "#475569")
        self.mode_label.configure(bg=color)
        self.mode_var.set(f"MODE: {tel.mode.upper()}")
        self.steer_var.set(f"Steering: {tel.steering:+.3f} ({wheel_angle_deg(tel.steering):+.1f}°)")
        self.long_var.set(f"Longitudinal: {tel.longitudinal:+.3f}")
        self.metrics_var.set(
            f"Inf: {tel.inference_ms:.3f} ms | Loop: {tel.loop_hz:.0f} Hz | "
            f"RX: {tel.packets_received} (drop {tel.packets_rejected}) | "
            f"CPU: {tel.cpu_percent:.1f}% | RAM: {tel.memory_mb:.1f} MB"
        )
        self.imu_var.set(
            f"Gyro: ({tel.gyro[0]:+.2f}, {tel.gyro[1]:+.2f}, {tel.gyro[2]:+.2f}) | "
            f"Accel: ({tel.accel[0]:+.2f}, {tel.accel[1]:+.2f}, {tel.accel[2]:+.2f})"
        )
        self._draw(tel)
        self.root.after(33, self._tick)

    def run(self) -> None:
        self.listener.start()
        self._tick()
        self.root.mainloop()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_EDGE_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_MONITOR_PORT)
    args = parser.parse_args()

    listener = TelemetryUdpListener(args.host, args.port)
    app = SteeringDashboardApp(listener)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
