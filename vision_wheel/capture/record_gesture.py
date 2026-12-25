"""Interactive 10-second webcam gesture recorder for the vision_wheel 7-gesture dataset."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import time
from typing import Callable

from vision_wheel.capture.two_hand_source import (
    TwoHandCaptureSource,
    compute_wheel_metrics,
    draw_two_hand_overlay,
    save_two_hand_csv,
)
from vision_wheel.config import (
    DEFAULT_COUNTDOWN_S,
    DEFAULT_RECORD_DURATION_S,
    RAW_RECORDINGS_DIR,
    RECORDABLE_GESTURES,
    VALID_RECORD_LABELS,
)
from vision_wheel.messages import TwoHandFrameMessage

WINDOW_NAME = "VisionWheel 10s Gesture Recorder"


def _ensure_preview_window(cv2: object) -> None:
    """Create and raise the OpenCV preview window so it is never hidden behind an IDE."""
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 960, 540)
    cv2.moveWindow(WINDOW_NAME, 80, 60)
    try:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass


def _poll_console_key() -> int:
    """Non-blocking single-key poll from Windows console if available; returns -1 otherwise."""
    if sys.platform != "win32":
        return -1
    try:
        import msvcrt

        if msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch:
                return ord(ch)
    except Exception:
        pass
    return -1


def _count_existing_clips(output_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for name, _ in RECORDABLE_GESTURES:
        folder = output_dir / name.lower()
        counts[name] = len(list(folder.glob("*.csv"))) if folder.exists() else 0
    return counts


def _menu_footer_lines(clip_counts: dict[str, int]) -> tuple[str, ...]:
    items = [f"{idx}:{name}[{clip_counts.get(name, 0)}]" for idx, (name, _) in enumerate(RECORDABLE_GESTURES, start=1)]
    return (
        "Press 1-8 (on this window or terminal) to record 10s | Q/ESC to quit",
        "  ".join(items[:4]),
        "  ".join(items[4:]),
    )


def prompt_gesture_choice(input_fn: Callable[[str], str] = input) -> str:
    """Display numbered gesture menu and return the chosen label."""
    print("\n=== VisionWheel 10-Second Gesture Recorder ===", flush=True)
    for idx, (name, desc) in enumerate(RECORDABLE_GESTURES, start=1):
        print(f"  {idx}. {name:12s} - {desc}", flush=True)
    while True:
        raw = input_fn(f"Choose gesture [1-{len(RECORDABLE_GESTURES)} or name]: ").strip()
        if raw.isdigit():
            choice = int(raw)
            if 1 <= choice <= len(RECORDABLE_GESTURES):
                return RECORDABLE_GESTURES[choice - 1][0]
        upper = raw.upper()
        if upper in VALID_RECORD_LABELS:
            return upper
        print(f"Invalid choice {raw!r}. Enter 1-{len(RECORDABLE_GESTURES)} or a valid gesture name.", flush=True)


def record_gesture_clip(
    label: str,
    duration_s: float = DEFAULT_RECORD_DURATION_S,
    countdown_s: float = DEFAULT_COUNTDOWN_S,
    camera_index: int = 0,
    mirror: bool = True,
    output_dir: Path = RAW_RECORDINGS_DIR,
    preview: bool = True,
    min_confidence: float = 0.35,
    source: TwoHandCaptureSource | None = None,
    max_frames: int | None = None,
    keep_window_open: bool = False,
) -> tuple[Path, dict[str, float | int]]:
    """Record one labeled gesture clip for ``duration_s`` seconds and save to CSV."""
    if label not in VALID_RECORD_LABELS:
        raise ValueError(f"label must be one of {VALID_RECORD_LABELS}, got {label!r}")
    if duration_s <= 0.0:
        raise ValueError("duration_s must be > 0")

    cv2 = None
    if preview:
        import cv2 as _cv2

        cv2 = _cv2
        _ensure_preview_window(cv2)

    owns_source = source is None
    cap_src = source or TwoHandCaptureSource(
        camera_index=camera_index,
        mirror=mirror,
        min_confidence=min_confidence,
    )

    rows: list[tuple[TwoHandFrameMessage, str]] = []
    counts = {0: 0, 1: 0, 2: 0}
    aborted = False

    try:
        # Countdown phase with live framing preview
        if countdown_s > 0.0:
            cd_end = time.monotonic() + countdown_s
            while True:
                rem = cd_end - time.monotonic()
                if rem <= 0.0:
                    break
                item = cap_src.read_frame()
                if item is None:
                    break
                msg, bgr = item
                if preview and cv2 is not None:
                    vis = draw_two_hand_overlay(
                        bgr,
                        msg,
                        status_lines=(
                            f"GET READY: {label} | Starting in {rem:.1f}s (keep hands inside box)",
                            f"Detected hands: {msg.num_hands}/2 | Press Q to cancel",
                        ),
                        guide_box=True,
                    )
                    cv2.imshow(WINDOW_NAME, vis)
                    key = cv2.waitKey(1) & 0xFF
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1 or key in (ord("q"), ord("Q"), 27):
                        aborted = True
                        break

        # Active recording phase
        if not aborted:
            t_start = time.monotonic()
            while True:
                elapsed = time.monotonic() - t_start
                if elapsed >= duration_s:
                    break
                if max_frames is not None and len(rows) >= max_frames:
                    break
                item = cap_src.read_frame()
                if item is None:
                    break
                msg, bgr = item
                rows.append((msg, label))
                counts[msg.num_hands] = counts.get(msg.num_hands, 0) + 1

                if preview and cv2 is not None:
                    wm = compute_wheel_metrics(msg.hands)
                    ang_txt = f"{wm['wheel_deg']:+.1f} deg" if wm["wheel_deg"] is not None else "--"
                    two_pct = 100.0 * counts[2] / max(1, len(rows))
                    vis = draw_two_hand_overlay(
                        bgr,
                        msg,
                        status_lines=(
                            f"REC [{label}] {elapsed:4.1f}/{duration_s:.1f}s | frames={len(rows)} | 2-hand={two_pct:.0f}%",
                            f"Hands={msg.num_hands}/2 | Wheel={ang_txt} | Press Q to stop early",
                        ),
                        guide_box=True,
                    )
                    cv2.imshow(WINDOW_NAME, vis)
                    key = cv2.waitKey(1) & 0xFF
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1 or key in (ord("q"), ord("Q"), 27):
                        break
    finally:
        if owns_source:
            cap_src.close()
        if preview and cv2 is not None and not keep_window_open:
            cv2.destroyAllWindows()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_path = output_dir / label.lower() / f"{label.lower()}_{stamp}.csv"
    save_two_hand_csv(out_path, rows)

    total = len(rows)
    stats: dict[str, float | int] = {
        "frames": total,
        "two_hand_frames": counts[2],
        "one_hand_frames": counts[1],
        "zero_hand_frames": counts[0],
        "two_hand_pct": round(100.0 * counts[2] / max(1, total), 1),
        "one_hand_pct": round(100.0 * counts[1] / max(1, total), 1),
        "zero_hand_pct": round(100.0 * counts[0] / max(1, total), 1),
    }
    return out_path, stats


def _print_clip_summary(label: str, out_path: Path, stats: dict[str, float | int]) -> None:
    print(
        f"Saved {stats['frames']} frames -> {out_path}\n"
        f"  Detection quality: 2-hand={stats['two_hand_pct']}% | "
        f"1-hand={stats['one_hand_pct']}% | 0-hand={stats['zero_hand_pct']}%",
        flush=True,
    )
    if stats["two_hand_pct"] < 60.0 and label in (
        "STEER",
        "FIST",
        "INDEX_ACCEL",
        "PINKY_BRAKE",
        "THUMBS_UP_BOTH",
        "CROSS_SPIN",
    ):
        print(
            "  Tip: 2-hand detection was below 60%. Try raising both fists slightly into the green box "
            "or tilting the camera slightly down.",
            flush=True,
        )
    elif (stats["one_hand_pct"] + stats["two_hand_pct"]) < 60.0 and label in (
        "THUMBS_UP_RIGHT",
        "THUMBS_DOWN_RIGHT",
    ):
        print(
            "  Tip: Right-hand detection was below 60%. Keep your right hand clearly inside the green box.",
            flush=True,
        )


def run_interactive_camera_recorder(
    duration_s: float = DEFAULT_RECORD_DURATION_S,
    countdown_s: float = DEFAULT_COUNTDOWN_S,
    camera_index: int = 0,
    mirror: bool = True,
    output_dir: Path = RAW_RECORDINGS_DIR,
    preview: bool = True,
    min_confidence: float = 0.35,
    source: TwoHandCaptureSource | None = None,
    key_poll_fn: Callable[[], int] | None = None,
) -> list[Path]:
    """Keep the live camera preview open continuously and trigger 10s recordings via keys 1-8."""
    cv2 = None
    if preview:
        import cv2 as _cv2

        cv2 = _cv2
        _ensure_preview_window(cv2)

    print("Opening camera & loading MediaPipe (takes ~5s)...", flush=True)
    owns_source = source is None
    cap_src = source or TwoHandCaptureSource(
        camera_index=camera_index,
        mirror=mirror,
        min_confidence=min_confidence,
    )

    clip_counts = _count_existing_clips(output_dir)
    saved_paths: list[Path] = []
    last_banner = "LIVE PREVIEW READY — Press 1-8 on the camera window to record 10s"

    print("\n=== VisionWheel Live Camera Gesture Recorder ===", flush=True)
    for idx, (name, desc) in enumerate(RECORDABLE_GESTURES, start=1):
        print(f"  {idx}. {name:18s} [{clip_counts.get(name, 0)} clips] - {desc}", flush=True)
    print("Camera window is open! Click the camera window (or press 1-8 here) to record, Q/ESC to quit.", flush=True)

    try:
        while True:
            item = cap_src.read_frame()
            if item is None:
                break
            msg, bgr = item
            wm = compute_wheel_metrics(msg.hands)
            ang_txt = f"{wm['wheel_deg']:+.1f} deg" if wm["wheel_deg"] is not None else "--"

            key = -1
            if preview and cv2 is not None:
                vis = draw_two_hand_overlay(
                    bgr,
                    msg,
                    status_lines=(
                        last_banner,
                        f"Hands={msg.num_hands}/2 | Wheel={ang_txt} | Keep hands inside green box",
                    ),
                    guide_box=True,
                    footer_lines=_menu_footer_lines(clip_counts),
                )
                cv2.imshow(WINDOW_NAME, vis)
                key = cv2.waitKey(1) & 0xFF
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == 255:
                    key = -1
            if key == -1:
                key = key_poll_fn() if key_poll_fn is not None else _poll_console_key()

            if key in (ord("q"), ord("Q"), 27):
                break
            if ord("1") <= key <= ord(str(len(RECORDABLE_GESTURES))):
                idx = key - ord("1")
                label = RECORDABLE_GESTURES[idx][0]
                print(f"\nStarting {label} ({duration_s:.1f}s after {countdown_s:.1f}s countdown)...", flush=True)
                out_path, stats = record_gesture_clip(
                    label=label,
                    duration_s=duration_s,
                    countdown_s=countdown_s,
                    output_dir=output_dir,
                    preview=preview,
                    source=cap_src,
                    keep_window_open=True,
                )
                _print_clip_summary(label, out_path, stats)
                clip_counts[label] = clip_counts.get(label, 0) + 1
                saved_paths.append(out_path)
                last_banner = f"SAVED {label} ({stats['frames']}f, 2-hand={stats['two_hand_pct']}%) — Press 1-8 or Q"
    finally:
        if owns_source:
            cap_src.close()
        if preview and cv2 is not None:
            cv2.destroyAllWindows()
    return saved_paths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gesture", choices=VALID_RECORD_LABELS, default=None, help="Record one specific gesture and exit")
    parser.add_argument("--duration", type=float, default=DEFAULT_RECORD_DURATION_S, help="Recording duration in seconds")
    parser.add_argument("--countdown", type=float, default=DEFAULT_COUNTDOWN_S, help="Pre-record countdown in seconds")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--min-confidence", type=float, default=0.35)
    parser.add_argument("--output-dir", type=Path, default=RAW_RECORDINGS_DIR)
    args = parser.parse_args()

    if args.gesture is None:
        run_interactive_camera_recorder(
            duration_s=args.duration,
            countdown_s=args.countdown,
            camera_index=args.camera_index,
            mirror=not args.no_mirror,
            output_dir=args.output_dir,
            preview=not args.no_preview,
            min_confidence=args.min_confidence,
        )
        return 0

    print(
        f"\nOpening camera & loading MediaPipe for {args.gesture} ({args.duration:.1f}s, countdown {args.countdown:.1f}s)...",
        flush=True,
    )
    out_path, stats = record_gesture_clip(
        label=args.gesture,
        duration_s=args.duration,
        countdown_s=args.countdown,
        camera_index=args.camera_index,
        mirror=not args.no_mirror,
        output_dir=args.output_dir,
        preview=not args.no_preview,
        min_confidence=args.min_confidence,
    )
    _print_clip_summary(args.gesture, out_path, stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
