"""Isolated CLI entrypoint for VisionWheel two-fist steering & 7-gesture control."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from vision_wheel.capture.two_hand_source import TwoHandCaptureSource
from vision_wheel.config import DEFAULT_MAX_STEER_DEG, DEFAULT_STEER_DEADZONE
from vision_wheel.engine.pipeline import VisionWheelPipeline
from vision_wheel.output.dashboard import render_dashboard
from vision_wheel.output.game_mapper import VisionWheelGameMapper, create_keyboard_backend


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VisionWheel — isolated two-fist steering & 7-gesture controller for Asphalt Legends"
    )
    parser.add_argument(
        "--source",
        choices=("webcam", "video"),
        default="webcam",
        help="Input source (default: webcam)",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--video", type=Path, default=None, help="Video file path when --source video")
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal mirror")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use MockKeyBackend (no Windows key injection)",
    )
    parser.add_argument(
        "--arrows",
        action="store_true",
        help="Use Arrow keys (UP/DOWN/LEFT/RIGHT) instead of WASD",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV HUD window (headless replay)",
    )
    parser.add_argument(
        "--max-steer-deg",
        type=float,
        default=DEFAULT_MAX_STEER_DEG,
        help=f"Wheel tilt angle in degrees for full steering lock (default: {DEFAULT_MAX_STEER_DEG})",
    )
    parser.add_argument(
        "--steer-deadzone",
        type=float,
        default=DEFAULT_STEER_DEADZONE,
        help=f"Neutral steering deadzone in [0, 0.5] to ignore small tilts (default: {DEFAULT_STEER_DEADZONE})",
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    if args.source == "video":
        if args.video is None:
            raise SystemExit("--video <path> is required when --source video")
        cap = TwoHandCaptureSource(
            video_path=args.video,
            mirror=not args.no_mirror,
            use_video_mode=True,
        )
    else:
        cap = TwoHandCaptureSource(
            camera_index=args.camera,
            mirror=not args.no_mirror,
            use_video_mode=True,
        )

    backend = create_keyboard_backend(dry_run=args.dry_run)
    mapper = VisionWheelGameMapper(backend=backend, arrows=args.arrows)
    pipeline = VisionWheelPipeline(
        max_steer_deg=args.max_steer_deg,
        steer_deadzone=args.steer_deadzone,
    )
    window_name = "VisionWheel Controller"

    prev_t = time.monotonic()
    fps = 0.0
    frames_seen = 0
    active_frames = 0
    nitro_events = 0
    spin_events = 0

    print(
        f"Starting VisionWheel (source={args.source}, dry_run={args.dry_run}, "
        f"arrows={args.arrows}, max_steer_deg={args.max_steer_deg})"
    )
    print("Gesture ON: Right-hand THUMBS_UP | OFF: Right-hand THUMBS_DOWN | Keys: [C] Calibrate [R] Reset [Q/ESC] Quit")

    try:
        with cap:
            while True:
                item = cap.read_frame()
                if item is None:
                    break
                msg, bgr = item

                now = time.monotonic()
                dt = max(1e-4, now - prev_t)
                prev_t = now
                fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0.0 else (1.0 / dt)

                out = pipeline.process_frame(msg)
                held = mapper.apply(out.control, now=now)

                frames_seen += 1
                if out.control.controller_active:
                    active_frames += 1
                if out.control.nitro:
                    nitro_events += 1
                if out.control.spin:
                    spin_events += 1

                if not args.no_display:
                    vis = render_dashboard(
                        bgr=bgr,
                        msg=msg,
                        out=out,
                        held_keys=held,
                        fps=fps,
                        dry_run=args.dry_run,
                    )
                    cv2.imshow(window_name, vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        break
                    if key in (ord("c"), ord("C")) and out.steering.wheel.raw_angle_rad is not None:
                        neutral = pipeline.calibrate_neutral(out.steering.wheel.raw_angle_rad)
                        print(f"Calibrated neutral wheel angle: {np.rad2deg(neutral):+.1f} deg")
                    if key in (ord("r"), ord("R")):
                        mapper.release_all()
                        pipeline.reset()
                        print("Reset VisionWheel pipeline and released all keys.")
    finally:
        mapper.release_all()
        if not args.no_display:
            cv2.destroyAllWindows()
        print(
            f"Stopped VisionWheel: frames={frames_seen} active={active_frames} "
            f"nitro={nitro_events} spin={spin_events}"
        )


def main(argv: list[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
