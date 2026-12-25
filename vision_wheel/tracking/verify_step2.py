"""Step 2 verification script: replay recorded STEER/FIST CSVs and sample videos."""

from __future__ import annotations

import numpy as np

from vision_wheel.capture.two_hand_source import TwoHandCaptureSource, load_two_hand_csv
from vision_wheel.config import PROJECT_ROOT, RAW_RECORDINGS_DIR
from vision_wheel.messages import TwoHandFrameMessage
from vision_wheel.tracking.virtual_imu import VirtualSteeringPipeline


def _summarize_replay(name: str, frames: list[TwoHandFrameMessage]) -> None:
    if not frames:
        print(f"[{name}] No frames found.")
        return

    pipe = VirtualSteeringPipeline(max_steer_deg=32.0)
    calibrated = False

    n_total = len(frames)
    n_two = n_one = n_zero = 0
    n_hold = n_decay = n_swapped = 0
    target_steers: list[float] = []
    raw_cnn_steers: list[float] = []
    smooth_steers: list[float] = []
    gyro_z_vals: list[float] = []
    accel_y_vals: list[float] = []
    latencies: list[float] = []

    for frame in frames:
        if frame.num_hands == 2:
            n_two += 1
        elif frame.num_hands == 1:
            n_one += 1
        else:
            n_zero += 1

        res = pipe.process_frame(frame)
        if not calibrated and res.wheel.status == "tracking" and res.wheel.raw_angle_rad is not None:
            pipe.calibrate_neutral(res.wheel.raw_angle_rad)
            calibrated = True
            res = pipe.process_frame(frame)

        if res.wheel.status == "hold":
            n_hold += 1
        elif res.wheel.status == "decay":
            n_decay += 1
        if res.wheel.continuity_swapped:
            n_swapped += 1

        target_steers.append(res.wheel.normalized_steering)
        raw_cnn_steers.append(res.raw_cnn_steering)
        smooth_steers.append(res.smooth_steering)
        gyro_z_vals.append(float(res.last_imu[2]))
        accel_y_vals.append(float(res.last_imu[4]))
        latencies.append(res.cnn_latency_ms)

    ts_arr = np.array(target_steers, dtype=np.float32)
    raw_arr = np.array(raw_cnn_steers, dtype=np.float32)
    sm_arr = np.array(smooth_steers, dtype=np.float32)
    gz_arr = np.array(gyro_z_vals, dtype=np.float32)
    ay_arr = np.array(accel_y_vals, dtype=np.float32)
    lat_arr = np.array(latencies, dtype=np.float32)

    mae_raw = float(np.mean(np.abs(raw_arr - ts_arr)))
    mae_smooth = float(np.mean(np.abs(sm_arr - ts_arr)))
    corr = (
        float(np.corrcoef(ts_arr, sm_arr)[0, 1])
        if ts_arr.std() > 1e-4 and sm_arr.std() > 1e-4
        else 0.0
    )
    duration = frames[-1].timestamp - frames[0].timestamp if n_total > 1 else 0.0

    print(f"\n=== {name} ===")
    print(f"  Frames: {n_total} ({duration:.2f} s)")
    print(
        f"  Hands:  2h={100*n_two/n_total:.1f}% | 1h={100*n_one/n_total:.1f}% | 0h={100*n_zero/n_total:.1f}%"
    )
    print(f"  Drops:  hold={n_hold} | decay={n_decay} | continuity_swaps={n_swapped}")
    print(f"  Target: min={ts_arr.min():+.3f} max={ts_arr.max():+.3f} std={ts_arr.std():.3f}")
    print(f"  CNNRaw: min={raw_arr.min():+.3f} max={raw_arr.max():+.3f} MAE={mae_raw:.3f}")
    print(f"  Smooth: min={sm_arr.min():+.3f} max={sm_arr.max():+.3f} MAE={mae_smooth:.3f} corr={corr:+.3f}")
    print(
        f"  VirtIMU: gyro_z=[{gz_arr.min():+.2f}, {gz_arr.max():+.2f}] rad/s | "
        f"accel_y=[{ay_arr.min():+.2f}, {ay_arr.max():+.2f}] m/s^2"
    )
    print(
        f"  Latency: median={np.median(lat_arr):.3f} ms | p95={np.percentile(lat_arr, 95):.3f} ms"
    )


def main() -> None:
    print("Vision Wheel - Step 2 Verification (WheelTracker -> VirtualIMU -> motion_cnn_v2_quant)")

    # 1. Recorded STEER & FIST CSVs
    for folder in ("steer", "fist"):
        csv_dir = RAW_RECORDINGS_DIR / folder
        if not csv_dir.exists():
            continue
        for csv_path in sorted(csv_dir.glob("*.csv")):
            rows = load_two_hand_csv(csv_path)
            frames = [msg for msg, _ in rows]
            _summarize_replay(f"CSV {folder}/{csv_path.name}", frames)

    # 2. Sample videos (if present in repo root)
    for video_name in ("1 to 6.mp4", "7 to 8.mp4"):
        video_path = PROJECT_ROOT / video_name
        if not video_path.exists():
            continue
        frames: list[TwoHandFrameMessage] = []
        with TwoHandCaptureSource(video_path=video_path, use_video_mode=True) as cap:
            while True:
                item = cap.read_frame()
                if item is None:
                    break
                msg, _bgr = item
                frames.append(msg)
        _summarize_replay(f"VIDEO {video_name}", frames)


if __name__ == "__main__":
    main()
