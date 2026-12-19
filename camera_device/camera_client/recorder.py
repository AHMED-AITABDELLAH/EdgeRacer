"""Record labeled hand-landmark sessions (synthetic or webcam) to ml/datasets/raw/vision/."""

from __future__ import annotations

import argparse
import re
import time
from datetime import datetime
from pathlib import Path

from camera_device.camera_client.acquisition import (
    WebcamLandmarkSource,
    save_landmark_csv,
)
from camera_device.camera_client.camera_config import CameraClientConfig
from ml.data_generation.vision_simulator import generate_static_session
from shared.config import PROJECT_ROOT, STATIC_GESTURES, VALID_GESTURES

VISION_RAW_DIR = PROJECT_ROOT / "ml" / "datasets" / "raw" / "vision"
LABEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def record_synthetic_session(
    label: str,
    n_frames: int = 45,
    fps: float = 30.0,
    seed: int = 42,
    handedness: str | None = None,
    output_dir: Path = VISION_RAW_DIR,
) -> Path:
    """Generate and save one labeled synthetic landmark session CSV."""
    if label not in STATIC_GESTURES:
        raise ValueError(f"Synthetic static recording requires label in {STATIC_GESTURES}, got {label!r}")
    frames = generate_static_session(
        session_id=seed,
        label=label,
        n_frames=n_frames,
        fps=fps,
        seed=seed,
        handedness=handedness,
    )
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    out_path = output_dir / f"{label}_{timestamp}.csv"
    return save_landmark_csv(out_path, frames)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, choices=VALID_GESTURES)
    parser.add_argument("--source", choices=("synthetic", "webcam"), default="synthetic")
    parser.add_argument("--duration", type=float, default=2.0, help="Recording duration in seconds")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--handedness", choices=("Left", "Right"), default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()

    if not LABEL_PATTERN.fullmatch(args.label):
        parser.error("Invalid label")
    if args.duration <= 0:
        parser.error("--duration must be > 0")

    if args.source == "synthetic":
        n_frames = max(5, int(round(args.duration * args.fps)))
        out = record_synthetic_session(
            label=args.label,
            n_frames=n_frames,
            fps=args.fps,
            seed=args.seed,
            handedness=args.handedness,
        )
        print(f"Saved {n_frames} synthetic '{args.label}' frames to {out}")
        return 0

    cfg = CameraClientConfig(source="webcam", camera_index=args.camera_index, target_fps=args.fps)
    recorded = []
    deadline = time.monotonic() + args.duration
    with WebcamLandmarkSource(cfg, preview=args.preview) as cam:
        while time.monotonic() < deadline:
            msg, quit_req = cam.read_frame()
            recorded.append((msg, args.label))
            if quit_req:
                break
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    out = VISION_RAW_DIR / f"{args.label}_{timestamp}.csv"
    save_landmark_csv(out, recorded)
    print(f"Saved {len(recorded)} webcam '{args.label}' frames to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
