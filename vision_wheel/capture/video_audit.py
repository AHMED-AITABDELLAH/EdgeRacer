"""Step 1 video audit tool: inspect 2-hand detection, wheel angles, and gesture signatures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from vision_wheel.capture.two_hand_source import (
    TwoHandCaptureSource,
    compute_hand_metrics,
    compute_wheel_metrics,
    draw_two_hand_overlay,
)
from vision_wheel.config import AUDIT_OUTPUT_DIR
from vision_wheel.messages import TwoHandFrameMessage

DEFAULT_AUDIT_VIDEOS: tuple[Path, ...] = (
    Path(r"C:\Users\ahmed\OneDrive\Pictures\Camera Roll\1 to 6.mp4"),
    Path(r"C:\Users\ahmed\OneDrive\Pictures\Camera Roll\7 to 8.mp4"),
)


def summarize_audit_frames(
    video_name: str,
    fps: float,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute detection rates, framing stats, and candidate gesture timestamps."""
    total = len(records)
    counts = {0: 0, 1: 0, 2: 0}
    wrist_ys: list[float] = []
    wheel_angles: list[float] = []
    dxs: list[float] = []
    cross_times: list[float] = []
    index_times: list[float] = []
    pinky_times: list[float] = []
    thumb_times: list[float] = []

    for rec in records:
        n = int(rec["num_hands"])
        counts[n] = counts.get(n, 0) + 1
        t = float(rec["t"])
        if rec["dx"] is not None:
            dxs.append(float(rec["dx"]))
            if float(rec["dx"]) <= 0.20:
                cross_times.append(round(t, 2))
        if rec["wheel_deg"] is not None:
            wheel_angles.append(float(rec["wheel_deg"]))
        idx_hit = False
        pnk_hit = False
        thb_hit = False
        for hm in rec["hands"]:
            wrist_ys.append(float(hm["wrist_y"]))
            if hm["index_z"] <= -0.35 or (hm["index_w"] >= 1.85 and hm["middle_w"] <= 1.35):
                idx_hit = True
            if hm["pinky_w"] >= 1.05 and hm["ring_w"] <= 0.95:
                pnk_hit = True
            if hm["thumb_w"] >= 1.80 and hm["thumb_up_cos"] >= 0.65 and hm["middle_w"] <= 1.35:
                thb_hit = True
        if idx_hit:
            index_times.append(round(t, 2))
        if pnk_hit:
            pinky_times.append(round(t, 2))
        if thb_hit:
            thumb_times.append(round(t, 2))

    def _pct(c: int) -> float:
        return round((100.0 * c / total) if total else 0.0, 1)

    return {
        "video": video_name,
        "fps": round(fps, 2),
        "total_frames": total,
        "duration_s": round(total / max(1.0, fps), 2),
        "hand_counts": counts,
        "hand_pct": {"0": _pct(counts[0]), "1": _pct(counts[1]), "2": _pct(counts[2])},
        "wrist_y_median": round(float(np.median(wrist_ys)), 3) if wrist_ys else None,
        "wrist_y_p90": round(float(np.percentile(wrist_ys, 90)), 3) if wrist_ys else None,
        "wheel_deg_min": round(min(wheel_angles), 1) if wheel_angles else None,
        "wheel_deg_max": round(max(wheel_angles), 1) if wheel_angles else None,
        "dx_median": round(float(np.median(dxs)), 3) if dxs else None,
        "dx_min": round(min(dxs), 3) if dxs else None,
        "candidate_timestamps_s": {
            "cross_spin": cross_times[:25],
            "index_accel": index_times[:25],
            "pinky_brake": pinky_times[:25],
            "thumbs_up_nitro": thumb_times[:25],
        },
    }


def _build_contact_sheet(tiles: list[np.ndarray], cols: int = 4) -> np.ndarray | None:
    import cv2

    if not tiles:
        return None
    th, tw = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        resized = cv2.resize(tile, (tw, th)) if tile.shape[:2] != (th, tw) else tile
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = resized
    return sheet


def audit_video(
    video_path: Path,
    output_dir: Path = AUDIT_OUTPUT_DIR,
    mirror: bool = True,
    use_video_mode: bool = False,
    sample_interval_s: float = 0.75,
    min_confidence: float = 0.30,
) -> dict[str, Any]:
    """Run MediaPipe 2-hand audit on one video and save contact sheet + metrics."""
    import cv2

    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    tiles: list[np.ndarray] = []
    next_tile_t = 0.0

    with TwoHandCaptureSource(
        video_path=video_path,
        mirror=mirror,
        use_video_mode=use_video_mode,
        min_confidence=min_confidence,
    ) as src:
        fps = src.fps
        while True:
            item = src.read_frame()
            if item is None:
                break
            msg, bgr = item
            t = msg.timestamp
            wm = compute_wheel_metrics(msg.hands)
            hand_metrics = [compute_hand_metrics(h) for h in msg.hands]
            records.append(
                {
                    "seq": msg.sequence,
                    "t": t,
                    "num_hands": msg.num_hands,
                    "dx": wm["dx"],
                    "wheel_deg": wm["wheel_deg"],
                    "hands": hand_metrics,
                }
            )

            if t + 1e-6 >= next_tile_t:
                next_tile_t += sample_interval_s
                dx_txt = f"{wm['dx']:.2f}" if wm["dx"] is not None else "--"
                ang_txt = f"{wm['wheel_deg']:+.1f}d" if wm["wheel_deg"] is not None else "--"
                h_txt = " ".join(
                    f"{h.slot[0].upper()}:Iz{m['index_z']:+.2f}/Pw{m['pinky_w']:.2f}/Tw{m['thumb_w']:.2f}"
                    for h, m in zip(msg.hands, hand_metrics)
                )
                lines = (
                    f"t={t:5.2f}s n={msg.num_hands} dx={dx_txt} ang={ang_txt}",
                    h_txt or "no hands detected",
                )
                annotated = draw_two_hand_overlay(bgr, msg, status_lines=lines, guide_box=True)
                tiles.append(cv2.resize(annotated, (400, 225)))

    summary = summarize_audit_frames(video_path.name, fps, records)
    sheet = _build_contact_sheet(tiles, cols=4)
    if sheet is not None:
        sheet_path = output_dir / f"{video_path.stem.replace(' ', '_')}_contact_sheet.png"
        cv2.imwrite(str(sheet_path), sheet)
        summary["contact_sheet"] = str(sheet_path)
    return summary


def play_video_audit(
    video_path: Path,
    mirror: bool = True,
    use_video_mode: bool = False,
    min_confidence: float = 0.30,
) -> None:
    """Interactive OpenCV playback with 2-hand landmarks and live metrics."""
    import cv2

    with TwoHandCaptureSource(
        video_path=video_path,
        mirror=mirror,
        use_video_mode=use_video_mode,
        min_confidence=min_confidence,
    ) as src:
        delay_ms = max(1, int(round(1000.0 / src.fps)))
        paused = False
        last_vis: np.ndarray | None = None
        while True:
            if not paused or last_vis is None:
                item = src.read_frame()
                if item is None:
                    break
                msg, bgr = item
                wm = compute_wheel_metrics(msg.hands)
                hms = [compute_hand_metrics(h) for h in msg.hands]
                dx_txt = f"{wm['dx']:.2f}" if wm["dx"] is not None else "--"
                ang_txt = f"{wm['wheel_deg']:+.1f} deg" if wm["wheel_deg"] is not None else "--"
                h_txt = " | ".join(
                    f"{h.slot}: Iz={m['index_z']:+.2f} Iw={m['index_w']:.2f} Pw={m['pinky_w']:.2f} Tw={m['thumb_w']:.2f}"
                    for h, m in zip(msg.hands, hms)
                )
                last_vis = draw_two_hand_overlay(
                    bgr,
                    msg,
                    status_lines=(
                        f"{video_path.name} | t={msg.timestamp:5.2f}s | hands={msg.num_hands} | dx={dx_txt} | wheel={ang_txt}",
                        h_txt or "No hands detected (SPACE=pause, Q=quit)",
                    ),
                )
            cv2.imshow("VisionWheel Step 1 Video Audit", last_vis)
            key = cv2.waitKey(0 if paused else delay_ms) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                paused = not paused
        cv2.destroyAllWindows()


def write_audit_outputs(summaries: list[dict[str, Any]], output_dir: Path = AUDIT_OUTPUT_DIR) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "audit_report.json"
    md_path = output_dir / "audit_summary.md"
    json_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    lines = [
        "# Step 1 Video Audit Summary",
        "",
        "Generated by `python -m vision_wheel.capture.video_audit`.",
        "",
    ]
    for s in summaries:
        pct = s["hand_pct"]
        cands = s["candidate_timestamps_s"]
        lines.extend(
            [
                f"## `{s['video']}` ({s['duration_s']} s, {s['total_frames']} frames @ {s['fps']} FPS)",
                f"- **Hand detection:** 2 hands = `{pct['2']}%`, 1 hand = `{pct['1']}%`, 0 hands = `{pct['0']}%`",
                f"- **Wrist Y (median / p90):** `{s['wrist_y_median']}` / `{s['wrist_y_p90']}` (values > 0.75 sit near bottom edge)",
                f"- **Wheel angle range:** `{s['wheel_deg_min']}°` to `{s['wheel_deg_max']}°` (median `dx = {s['dx_median']}`, min `dx = {s['dx_min']}`)",
                f"- **Candidate `CROSS_SPIN` timestamps (s):** `{cands['cross_spin']}`",
                f"- **Candidate `INDEX_ACCEL` timestamps (s):** `{cands['index_accel']}`",
                f"- **Candidate `PINKY_BRAKE` timestamps (s):** `{cands['pinky_brake']}`",
                f"- **Candidate `THUMBS_UP` timestamps (s):** `{cands['thumbs_up_nitro']}`",
                f"- **Contact sheet:** `{s.get('contact_sheet', 'none')}`",
                "",
            ]
        )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", nargs="*", type=Path, default=list(DEFAULT_AUDIT_VIDEOS))
    parser.add_argument("--output-dir", type=Path, default=AUDIT_OUTPUT_DIR)
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--video-mode", action="store_true", help="Use MediaPipe VIDEO tracking mode instead of IMAGE")
    parser.add_argument("--sample-interval", type=float, default=0.75, help="Seconds between contact-sheet tiles")
    parser.add_argument("--min-confidence", type=float, default=0.30)
    parser.add_argument("--play", action="store_true", help="Play videos interactively with landmark overlay")
    args = parser.parse_args()

    existing = [p for p in args.videos if p.exists()]
    if not existing:
        print("No audit video files found.", flush=True)
        return 1

    if args.play:
        for vp in existing:
            play_video_audit(
                vp,
                mirror=not args.no_mirror,
                use_video_mode=args.video_mode,
                min_confidence=args.min_confidence,
            )
        return 0

    summaries = [
        audit_video(
            vp,
            output_dir=args.output_dir,
            mirror=not args.no_mirror,
            use_video_mode=args.video_mode,
            sample_interval_s=args.sample_interval,
            min_confidence=args.min_confidence,
        )
        for vp in existing
    ]
    json_path, md_path = write_audit_outputs(summaries, output_dir=args.output_dir)
    print(f"Audit complete -> {json_path} and {md_path}", flush=True)
    for s in summaries:
        print(
            f"  {s['video']}: 2-hand={s['hand_pct']['2']}% 1-hand={s['hand_pct']['1']}% "
            f"0-hand={s['hand_pct']['0']}% wheel=[{s['wheel_deg_min']}, {s['wheel_deg_max']}] deg",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
