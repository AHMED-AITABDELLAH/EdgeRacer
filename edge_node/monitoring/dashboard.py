"""Real-time Tkinter steering-wheel, vision-gesture, and telemetry dashboard for EdgeRacer."""

from __future__ import annotations

import argparse
import math
import socket
import threading
import time
import tkinter as tk

from edge_node.monitoring.metrics import EdgeTelemetry
from shared.config import DEFAULT_EDGE_HOST, DEFAULT_MONITOR_PORT, STATIC_GESTURES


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
                    vision_status="stale",
                ), True
            return self._latest, False


class SteeringDashboardApp:
    """Lightweight 30 FPS Tkinter dashboard showing live steering wheel, pedals, vision gestures, and edge metrics."""

    MODE_COLORS = {
        "active": "#16a34a",
        "calibrating": "#d97706",
        "inactive": "#64748b",
        "emergency_neutral": "#dc2626",
        "stale": "#dc2626",
        "waiting": "#475569",
    }

    VISION_COLORS = {
        "active": "#16a34a",
        "waiting": "#475569",
        "stale": "#d97706",
        "disconnected": "#dc2626",
    }

    def __init__(self, listener: TelemetryUdpListener, pairing_url: str = "") -> None:
        self.listener = listener
        self.pairing_url = pairing_url
        self.root = tk.Tk()
        self.root.title("EdgeRacer — Live Steering, Vision & Edge Telemetry")
        self.root.configure(bg="#0f172a")
        self.root.geometry("820x525")
        self.root.resizable(False, False)

        self.mode_var = tk.StringVar(value="WAITING FOR EDGE NODE")
        self.steer_var = tk.StringVar(value="Steering: +0.000 (0.0°) | Longitudinal: +0.000")
        self.vision_var = tk.StringVar(value="Vision: WAITING | Hand: NO | Gesture: NONE (0.00)")
        self.metrics_var = tk.StringVar(value="Inf: 0.00 ms | Loop: 0 Hz | CPU: 0.0% | RAM: 0.0 MB")
        self.imu_var = tk.StringVar(value="Gyro: (0.00, 0.00, 0.00) | Accel: (0.00, 0.00, 0.00)")
        self.pairing_var = tk.StringVar(
            value=f"Phone Cam URL: {pairing_url}" if pairing_url else "Phone Cam URL: (pass --vision-source phone-web to pair)"
        )

        self.mode_label = tk.Label(
            self.root, textvariable=self.mode_var, font=("Segoe UI", 13, "bold"),
            fg="white", bg="#475569", pady=6,
        )
        self.mode_label.pack(fill="x", padx=16, pady=(12, 8))

        self.canvas = tk.Canvas(self.root, width=788, height=310, bg="#1e293b", highlightthickness=0)
        self.canvas.pack(padx=16, pady=4)

        tk.Label(self.root, textvariable=self.steer_var, font=("Consolas", 11, "bold"), fg="#e2e8f0", bg="#0f172a").pack()
        tk.Label(self.root, textvariable=self.vision_var, font=("Consolas", 10, "bold"), fg="#38bdf8", bg="#0f172a").pack()
        tk.Label(self.root, textvariable=self.metrics_var, font=("Consolas", 10), fg="#94a3b8", bg="#0f172a").pack(pady=(4, 0))
        tk.Label(self.root, textvariable=self.imu_var, font=("Consolas", 9), fg="#64748b", bg="#0f172a").pack(pady=(2, 0))
        tk.Label(self.root, textvariable=self.pairing_var, font=("Consolas", 9), fg="#38bdf8", bg="#0f172a").pack(pady=(2, 8))

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self) -> None:
        self.listener.stop()
        self.root.destroy()

    def _draw(self, tel: EdgeTelemetry) -> None:
        c = self.canvas
        c.delete("all")

        # Steering wheel center (left section)
        cx, cy, r = 155, 155, 92
        angle_deg = wheel_angle_deg(tel.steering)
        rad = math.radians(angle_deg)

        c.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#cbd5e1", width=12)
        c.create_oval(cx - 22, cy - 22, cx + 22, cy + 22, fill="#334155", outline="#94a3b8", width=2)

        for base_deg in (180.0, 0.0, 90.0):
            a = math.radians(base_deg) + rad
            x2 = cx + (r - 8) * math.cos(a)
            y2 = cy + (r - 8) * math.sin(a)
            c.create_line(cx, cy, x2, y2, fill="#94a3b8", width=8)

        top_a = math.radians(-90.0) + rad
        tx1 = cx + (r - 10) * math.cos(top_a)
        ty1 = cy + (r - 10) * math.sin(top_a)
        tx2 = cx + (r + 10) * math.cos(top_a)
        ty2 = cy + (r + 10) * math.sin(top_a)
        c.create_line(tx1, ty1, tx2, ty2, fill="#ef4444", width=6)
        c.create_polygon(cx - 6, cy - r - 18, cx + 6, cy - r - 18, cx, cy - r - 8, fill="#38bdf8")

        # Throttle / Brake vertical bar (middle section)
        bx, by_mid, bw, bh = 345, 155, 42, 100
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

        # Divider
        c.create_line(420, 16, 420, 294, fill="#334155", width=2)

        # Vision & Gestures panel (right section)
        vx = 440
        vis_color = self.VISION_COLORS.get(tel.vision_status, "#475569")
        c.create_text(vx, 26, anchor="w", text="CAMERA / VISION", fill="#e2e8f0", font=("Segoe UI", 10, "bold"))
        c.create_rectangle(vx + 150, 14, vx + 255, 38, fill=vis_color, outline="")
        c.create_text(vx + 202, 26, text=tel.vision_status.upper(), fill="white", font=("Segoe UI", 8, "bold"))

        hand_color = "#22c55e" if tel.hand_present else "#64748b"
        hand_txt = "HAND: YES" if tel.hand_present else "HAND: NO"
        c.create_rectangle(vx + 265, 14, vx + 335, 38, fill=hand_color, outline="")
        c.create_text(vx + 300, 26, text=hand_txt, fill="white", font=("Segoe UI", 8, "bold"))

        c.create_text(
            vx, 56, anchor="w",
            text=f"Gesture: {tel.vision_gesture} ({tel.vision_confidence:.2f}) | Src: {tel.vision_source}",
            fill="#38bdf8", font=("Consolas", 10, "bold"),
        )

        # Static class probability bars
        bar_x = vx + 115
        bar_w = 175
        for idx, cls in enumerate(STATIC_GESTURES):
            y = 86 + idx * 28
            p = max(0.0, min(1.0, float(tel.vision_probs.get(cls, 0.0))))
            c.create_text(vx, y + 7, anchor="w", text=cls, fill="#cbd5e1", font=("Consolas", 8))
            c.create_rectangle(bar_x, y, bar_x + bar_w, y + 14, fill="#0f172a", outline="#334155")
            if p > 0.01:
                fill_c = "#22c55e" if cls == tel.vision_gesture else "#38bdf8"
                c.create_rectangle(bar_x + 1, y + 1, bar_x + 1 + (bar_w - 2) * p, y + 13, fill=fill_c, outline="")
            c.create_text(bar_x + bar_w + 8, y + 7, anchor="w", text=f"{p:.2f}", fill="#94a3b8", font=("Consolas", 8))

        # Event badges (NITRO, DRIFT, SWIRL demo)
        ey = 242
        badges = [
            ("NITRO", tel.nitro_active, "#f59e0b"),
            ("DRIFT", tel.drift_active, "#a855f7"),
            (f"SWIRL {tel.last_swirl_dir or ''} ({tel.swirl_count})".strip(), tel.vision_gesture == "SWIRL", "#06b6d4"),
        ]
        bx_cur = vx
        for label, active, active_col in badges:
            w_box = 106 if "SWIRL" in label else 92
            bg = active_col if active else "#334155"
            c.create_rectangle(bx_cur, ey, bx_cur + w_box, ey + 28, fill=bg, outline="#475569")
            c.create_text(bx_cur + w_box // 2, ey + 14, text=label, fill="white", font=("Segoe UI", 8, "bold"))
            bx_cur += w_box + 10

        c.create_text(
            vx, 286, anchor="w",
            text=f"Vis RX: {tel.vision_packets_rx} (drop {tel.vision_packets_drop}) | Age: {tel.vision_age_ms:.0f} ms",
            fill="#94a3b8", font=("Consolas", 8),
        )

    def _tick(self) -> None:
        tel, _ = self.listener.snapshot()
        color = self.MODE_COLORS.get(tel.mode, "#475569")
        self.mode_label.configure(bg=color)
        self.mode_var.set(f"MODE: {tel.mode.upper()}")
        self.steer_var.set(
            f"Steering: {tel.steering:+.3f} ({wheel_angle_deg(tel.steering):+.1f}°) | Longitudinal: {tel.longitudinal:+.3f}"
        )
        self.vision_var.set(
            f"Vision: {tel.vision_status.upper()} ({tel.vision_source}) | "
            f"Hand: {'YES' if tel.hand_present else 'NO'} | "
            f"Gesture: {tel.vision_gesture} ({tel.vision_confidence:.2f}) | Swirls: {tel.swirl_count}"
        )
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
    parser.add_argument("--pairing-url", default="", help="Optional Smartphone 2 pairing URL to display")
    args = parser.parse_args()

    listener = TelemetryUdpListener(args.host, args.port)
    app = SteeringDashboardApp(listener, pairing_url=args.pairing_url)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
