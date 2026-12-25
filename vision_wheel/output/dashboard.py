"""Live OpenCV HUD dashboard for VisionWheel (all 7 gestures + virtual IMU + held keys)."""

from __future__ import annotations

import cv2
import numpy as np

from vision_wheel.capture.two_hand_source import draw_two_hand_overlay
from vision_wheel.engine.pipeline import PipelineFrameOutput
from vision_wheel.messages import TwoHandFrameMessage

_POSE_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "FIST": (226, 232, 240),
    "INDEX_ACCEL": (74, 222, 128),
    "PINKY_BRAKE": (96, 120, 248),
    "THUMBS_UP": (250, 204, 21),
    "THUMBS_DOWN": (180, 105, 255),
}


def _draw_steering_bar(
    img: np.ndarray,
    center_x: int,
    y: int,
    half_w: int,
    target_steer: float,
    cnn_steer: float,
) -> None:
    bar_h = 18
    x0, x1 = center_x - half_w, center_x + half_w
    cv2.rectangle(img, (x0, y), (x1, y + bar_h), (30, 41, 59), -1)
    cv2.rectangle(img, (x0, y), (x1, y + bar_h), (100, 116, 139), 1)
    cv2.line(img, (center_x, y - 4), (center_x, y + bar_h + 4), (248, 250, 252), 2)

    sx = int(round(center_x + float(np.clip(cnn_steer, -1.0, 1.0)) * half_w))
    left_x, right_x = min(center_x, sx), max(center_x, sx)
    color = (56, 189, 248) if cnn_steer >= 0.0 else (52, 211, 153)
    if right_x > left_x:
        cv2.rectangle(img, (left_x, y + 2), (right_x, y + bar_h - 2), color, -1)

    tx = int(round(center_x + float(np.clip(target_steer, -1.0, 1.0)) * half_w))
    cv2.line(img, (tx, y - 3), (tx, y + bar_h + 3), (255, 255, 255), 3)


def _draw_pose_badge(img: np.ndarray, x: int, y: int, side: str, label: str, conf: float) -> None:
    color = _POSE_COLORS_BGR.get(label, (203, 213, 225))
    text = f"{side}: {label} {100.0 * conf:4.0f}%"
    cv2.rectangle(img, (x, y - 24), (x + 250, y + 8), (15, 23, 42), -1)
    cv2.rectangle(img, (x, y - 24), (x + 250, y + 8), color, 2)
    cv2.putText(img, text, (x + 8, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 2)


def render_dashboard(
    bgr: np.ndarray,
    msg: TwoHandFrameMessage,
    out: PipelineFrameOutput,
    held_keys: set[str],
    fps: float,
    dry_run: bool = False,
) -> np.ndarray:
    """Render full VisionWheel HUD over a camera/video frame."""
    wheel = out.steering.wheel
    ctrl = out.control
    mode_tag = "DRY-RUN" if dry_run else "LIVE"
    active_tag = "ACTIVE" if ctrl.controller_active else "INACTIVE"
    keys_str = "+".join(sorted(held_keys)) if held_keys else "--"
    dx_str = f"{wheel.wrist_dx:.2f}" if wheel.wrist_dx is not None else "--"
    gz = float(out.steering.last_imu[2])
    ay = float(out.steering.last_imu[4])

    status_lines = [
        f"[{mode_tag} | {active_tag}] Keys: {keys_str} | Reason: {ctrl.reason}",
        f"STEER tgt={wheel.normalized_steering:+.2f} cnn={out.steering.smooth_steering:+.2f} ({wheel.status}) | dx={dx_str} | gz={gz:+.2f} ay={ay:+.2f}",
        f"Latency: CNN={out.steering.cnn_latency_ms:.2f}ms Pose={out.pose_latency_ms:.2f}ms | {fps:.1f} FPS | Cross={'CROSSED' if out.cross.crossed else ('ARMED' if out.cross.armed else 'WAIT')}",
    ]
    footer_lines = [
        "R-ThumbUp=ON  R-ThumbDn=OFF  2xIndex=ACCEL  2xPinky=BRAKE  2xThumbUp=NITRO  Cross=SPIN  |  [C]Cal  [R]Reset  [Q]Quit",
    ]

    vis = draw_two_hand_overlay(bgr, msg, status_lines=status_lines, footer_lines=footer_lines)
    h, w = vis.shape[:2]

    # Color-coded ACTIVE / INACTIVE pill on top-right
    pill_color = (34, 197, 94) if ctrl.controller_active else (100, 116, 139)
    cv2.rectangle(vis, (max(0, w - 140), 8), (w - 10, 42), pill_color, -1)
    cv2.putText(
        vis,
        active_tag,
        (max(0, w - 126), 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (15, 23, 42),
        2,
    )

    _draw_steering_bar(
        vis,
        center_x=w // 2,
        y=98,
        half_w=min(240, w // 3),
        target_steer=wheel.normalized_steering,
        cnn_steer=out.steering.smooth_steering,
    )

    badge_y = h - 46
    _draw_pose_badge(vis, 12, badge_y, "L", out.left_pose or "NONE", out.left_conf)
    _draw_pose_badge(vis, max(270, w - 262), badge_y, "R", out.right_pose or "NONE", out.right_conf)

    return vis
