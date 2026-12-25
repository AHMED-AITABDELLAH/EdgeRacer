"""Quick read-only live webcam preview for testing Step 2 steering + Step 3 pose MLP.

No game keys are injected. Press:
  - C: calibrate current wheel angle as neutral (level)
  - R: reset wheel tracker, Virtual IMU, and filters
  - Q / ESC: quit
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from vision_wheel.capture.two_hand_source import TwoHandCaptureSource, draw_two_hand_overlay
from vision_wheel.ml.train_pose_model import TFLitePoseClassifier
from vision_wheel.tracking.virtual_imu import VirtualSteeringPipeline

_POSE_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "FIST": (226, 232, 240),         # soft white/gray
    "INDEX_ACCEL": (74, 222, 128),   # green
    "PINKY_BRAKE": (96, 120, 248),   # red-orange
    "THUMBS_UP": (250, 204, 21),     # cyan/yellow-ish
    "THUMBS_DOWN": (180, 105, 255),  # magenta/pink
}


def _draw_steering_bar(
    img: np.ndarray,
    center_x: int,
    y: int,
    half_w: int,
    target_steer: float,
    cnn_steer: float,
) -> None:
    """Draw a horizontal steering bar showing target wheel angle vs. smoothed CNN output."""
    bar_h = 18
    x0, x1 = center_x - half_w, center_x + half_w
    cv2.rectangle(img, (x0, y), (x1, y + bar_h), (30, 41, 59), -1)
    cv2.rectangle(img, (x0, y), (x1, y + bar_h), (100, 116, 139), 1)
    # Center tick
    cv2.line(img, (center_x, y - 4), (center_x, y + bar_h + 4), (248, 250, 252), 2)

    # Filled bar for smoothed CNN steering
    sx = int(round(center_x + float(np.clip(cnn_steer, -1.0, 1.0)) * half_w))
    left_x, right_x = min(center_x, sx), max(center_x, sx)
    color = (56, 189, 248) if cnn_steer >= 0.0 else (52, 211, 153)
    if right_x > left_x:
        cv2.rectangle(img, (left_x, y + 2), (right_x, y + bar_h - 2), color, -1)

    # White diamond/line marker for raw wheel target
    tx = int(round(center_x + float(np.clip(target_steer, -1.0, 1.0)) * half_w))
    cv2.line(img, (tx, y - 3), (tx, y + bar_h + 3), (255, 255, 255), 3)


def _draw_pose_badge(
    img: np.ndarray,
    x: int,
    y: int,
    side: str,
    label: str,
    conf: float,
) -> None:
    color = _POSE_COLORS_BGR.get(label, (203, 213, 225))
    text = f"{side}: {label} {100.0 * conf:4.0f}%"
    cv2.rectangle(img, (x, y - 24), (x + 255, y + 8), (15, 23, 42), -1)
    cv2.rectangle(img, (x, y - 24), (x + 255, y + 8), color, 2)
    cv2.putText(img, text, (x + 8, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 2)


def run_live_preview(camera_index: int = 0, mirror: bool = True, max_steer_deg: float = 32.0) -> None:
    print("Loading VisionWheel live preview (MediaPipe + VirtualIMU CNN + 5-class Pose MLP)...")
    steering_pipe = VirtualSteeringPipeline(max_steer_deg=max_steer_deg)
    pose_clf = TFLitePoseClassifier()
    window_name = "VisionWheel Live Preview (Step 2 + Step 3)"

    prev_t = time.monotonic()
    fps = 0.0

    with TwoHandCaptureSource(camera_index=camera_index, mirror=mirror, use_video_mode=True) as cap:
        print("Camera open! Press C to calibrate neutral, R to reset, Q or ESC to quit.")
        while True:
            item = cap.read_frame()
            if item is None:
                break
            msg, bgr = item

            now = time.monotonic()
            dt = max(1e-4, now - prev_t)
            prev_t = now
            fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0.0 else (1.0 / dt)

            steer_res = steering_pipe.process_frame(msg)
            wheel = steer_res.wheel

            # Classify left & right hands with quantized 5-class pose MLP
            left_pred: tuple[str, float] | None = None
            right_pred: tuple[str, float] | None = None
            pose_lat_ms = 0.0
            if wheel.left_hand is not None:
                lbl, conf, _ = pose_clf.predict_hand(wheel.left_hand)
                left_pred = (lbl, conf)
                pose_lat_ms += pose_clf.last_latency_ms
            if wheel.right_hand is not None:
                lbl, conf, _ = pose_clf.predict_hand(wheel.right_hand)
                right_pred = (lbl, conf)
                pose_lat_ms += pose_clf.last_latency_ms

            dx_str = f"{wheel.wrist_dx:.2f}" if wheel.wrist_dx is not None else "--"
            gz = float(steer_res.last_imu[2])
            ay = float(steer_res.last_imu[4])
            status_lines = [
                f"STEER target={wheel.normalized_steering:+.2f} | CNN={steer_res.smooth_steering:+.2f} | status={wheel.status.upper()} | dx={dx_str}",
                f"IMU gz={gz:+.2f} rad/s ay={ay:+.2f} | CNN={steer_res.cnn_latency_ms:.2f}ms Pose={pose_lat_ms:.2f}ms | {fps:.1f} FPS",
            ]
            footer_lines = [
                "Controls: [C] Calibrate neutral level   [R] Reset   [Q/ESC] Quit   (Read-only preview, no keys pressed)",
            ]

            vis = draw_two_hand_overlay(bgr, msg, status_lines=status_lines, footer_lines=footer_lines)
            h, w = vis.shape[:2]

            # Steering bar below top banner
            _draw_steering_bar(
                vis,
                center_x=w // 2,
                y=78,
                half_w=min(240, w // 3),
                target_steer=wheel.normalized_steering,
                cnn_steer=steer_res.smooth_steering,
            )

            # Pose badges for left / right hands
            badge_y = h - 52
            if left_pred is not None:
                _draw_pose_badge(vis, 14, badge_y, "L", left_pred[0], left_pred[1])
            else:
                _draw_pose_badge(vis, 14, badge_y, "L", "NONE", 0.0)
            if right_pred is not None:
                _draw_pose_badge(vis, max(280, w - 269), badge_y, "R", right_pred[0], right_pred[1])
            else:
                _draw_pose_badge(vis, max(280, w - 269), badge_y, "R", "NONE", 0.0)

            cv2.imshow(window_name, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("c"), ord("C")) and wheel.raw_angle_rad is not None:
                neutral = steering_pipe.calibrate_neutral(wheel.raw_angle_rad)
                print(f"Calibrated neutral wheel angle: {np.rad2deg(neutral):+.1f} deg")
            if key in (ord("r"), ord("R")):
                steering_pipe.reset()
                print("Reset wheel tracker, Virtual IMU, and filters.")

    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="VisionWheel Step 2+3 read-only live webcam preview")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal webcam mirror")
    parser.add_argument("--max-steer-deg", type=float, default=32.0, help="Degrees for full steering lock")
    args = parser.parse_args()
    run_live_preview(camera_index=args.camera, mirror=not args.no_mirror, max_steer_deg=args.max_steer_deg)


if __name__ == "__main__":
    main()
