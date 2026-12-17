"""Step 5 verification: steering smoothness, phase lag, real-clip replay, and pipeline latency."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from destination.game_controller.keyboard_backend import MockKeyBackend
from destination.game_controller.mapper import GameControlMapper
from edge_node.control_state.state_manager import ControllerStateManager
from edge_node.motion_inference.predictor import TFLiteMotionPredictor
from edge_node.preprocessing.calibration import NeutralCalibrator
from iot_device.sensor_client.acquisition import load_phyphox_csv
from ml.data_generation.physics_simulator import GRAVITY, _minimum_jerk_blend, _rot_x, _rot_y, _rot_z
from shared.config import PROJECT_ROOT, SAMPLE_RATE_HZ, WINDOW_SAMPLES
from shared.messages import ControlStateMessage

REAL_DIR = PROJECT_ROOT / "ml" / "datasets" / "raw" / "real"
RESULTS_DIR = PROJECT_ROOT / "ml" / "evaluation" / "results"


def _build_benchmark_trajectory(duration_s: float = 20.0, seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic 20s driving scenario (neutral, sweep, S-bend, brake+turn, accel)."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * SAMPLE_RATE_HZ)
    dt = 1.0 / SAMPLE_RATE_HZ
    t = np.arange(n, dtype=np.float64) * dt

    steer = np.zeros(n, dtype=np.float64)
    long = np.zeros(n, dtype=np.float64)

    # 0-2s: neutral
    # 2-5s: smooth left turn (-0.75)
    u = _minimum_jerk_blend(np.linspace(0, 1, 60))
    steer[200:260] = -0.75 * u
    steer[260:450] = -0.75
    steer[450:510] = -0.75 * (1.0 - u)

    # 5.5-10.5s: smooth S-bend (sinusoidal chicane)
    s_mask = (t >= 5.5) & (t < 10.5)
    t_s = t[s_mask] - 5.5
    env = np.minimum(1.0, t_s / 0.5) * np.minimum(1.0, (5.0 - t_s) / 0.5)
    steer[s_mask] = 0.85 * env * np.sin(2.0 * np.pi * 0.35 * t_s)

    # 11-14.5s: simultaneous right turn (+0.70) + brake (-0.80)
    steer[1100:1160] = 0.70 * u
    steer[1160:1400] = 0.70
    steer[1400:1460] = 0.70 * (1.0 - u)
    long[1120:1180] = -0.80 * u
    long[1180:1380] = -0.80
    long[1380:1440] = -0.80 * (1.0 - u)

    # 15-18s: straight push/accelerate (+0.75)
    long[1500:1560] = 0.75 * u
    long[1560:1740] = 0.75
    long[1740:1800] = 0.75 * (1.0 - u)

    # Convert to 3D IMU signals in canonical frame with realistic noise & tremor
    theta = -steer * np.deg2rad(40.0)
    phi = np.where(long < 0.0, long * np.deg2rad(50.0), long * np.deg2rad(20.0))
    psi = 0.08 * theta
    r_wb = _rot_z(theta) @ _rot_y(phi) @ _rot_x(psi)
    accel_g = np.einsum("nij,j->ni", np.transpose(r_wb, (0, 2, 1)), np.array([GRAVITY, 0.0, 0.0]))

    r_rel = np.transpose(r_wb[:-1], (0, 2, 1)) @ r_wb[1:]
    omega = np.zeros((n, 3), dtype=np.float64)
    omega[:-1, 0] = (r_rel[:, 2, 1] - r_rel[:, 1, 2]) / (2.0 * dt)
    omega[:-1, 1] = (r_rel[:, 0, 2] - r_rel[:, 2, 0]) / (2.0 * dt)
    omega[:-1, 2] = (r_rel[:, 1, 0] - r_rel[:, 0, 1]) / (2.0 * dt)
    omega[-1] = omega[-2]

    dd_long = np.gradient(np.gradient(long, dt), dt)
    accel_lin = np.zeros((n, 3), dtype=np.float64)
    accel_lin[:, 2] = np.clip(0.12 * dd_long, -2.5, 2.5)

    tremor = np.sin(2.0 * np.pi * 5.8 * t)
    gyro = omega + rng.normal(0.0, 0.025, size=(n, 3)) + tremor[:, None] * 0.02
    accel = accel_g + accel_lin + rng.normal(0.0, 0.10, size=(n, 3)) + tremor[:, None] * 0.06

    sensor = np.hstack([gyro, accel]).astype(np.float32)
    targets = np.column_stack([steer, long]).astype(np.float32)
    return sensor, targets


def _estimate_lag_ms(ref: np.ndarray, pred: np.ndarray, step_ms: float) -> float:
    """Estimate phase lag in ms via normalized cross-correlation (positive = pred lags ref)."""
    ref_c = ref - np.mean(ref)
    pred_c = pred - np.mean(pred)
    corr = np.correlate(pred_c, ref_c, mode="full")
    lags = np.arange(-(len(ref) - 1), len(ref))
    best_lag = int(lags[int(np.argmax(corr))])
    return float(best_lag * step_ms)


def run_verification() -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    predictor = TFLiteMotionPredictor()
    calibrator = NeutralCalibrator()
    sm = ControllerStateManager(auto_activate=True)
    mapper = GameControlMapper(MockKeyBackend())

    sensor, targets = _build_benchmark_trajectory()
    calibrator.fit(sensor[:150])
    sm.on_calibration_complete()

    stride = 2  # 50 Hz control loop
    step_ms = stride * (1000.0 / SAMPLE_RATE_HZ)
    times_s, gt_steer, gt_long = [], [], []
    raw_steer, raw_long = [], []
    smooth_steer, smooth_long = [], []
    tick_latencies_ms = []

    predictor.reset_filters()
    for end in range(WINDOW_SAMPLES, len(sensor) + 1, stride):
        t_sim = end / float(SAMPLE_RATE_HZ)
        win = sensor[end - WINDOW_SAMPLES : end]

        t0 = time.perf_counter()
        cal_win = calibrator.transform(win)
        rs, rl = predictor.predict_raw(cal_win)
        # Run full smooth + state + JSON roundtrip + mapper tick for realistic latency
        ss, sl = predictor.predict_smooth(cal_win, timestamp=t_sim)
        msg = sm.step(t_sim, 0.01, True, True, ss, sl)
        decoded = ControlStateMessage.from_json(msg.to_json())
        mapper.apply(decoded, is_stale=False, now=t_sim)
        tick_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        times_s.append(t_sim)
        gt_steer.append(float(targets[end - 1, 0]))
        gt_long.append(float(targets[end - 1, 1]))
        raw_steer.append(rs)
        raw_long.append(rl)
        smooth_steer.append(ss)
        smooth_long.append(sl)

    times_arr = np.asarray(times_s)
    gt_s = np.asarray(gt_steer)
    gt_l = np.asarray(gt_long)
    raw_s = np.asarray(raw_steer)
    raw_l = np.asarray(raw_long)
    sm_s = np.asarray(smooth_steer)
    sm_l = np.asarray(smooth_long)

    # Neutral hold jitter (t in [1.0, 2.0] and [18.5, 20.0])
    neutral_mask = ((times_arr >= 1.0) & (times_arr <= 2.0)) | (times_arr >= 18.5)
    raw_neutral_std = float(np.std(raw_s[neutral_mask]))
    smooth_neutral_std = float(np.std(sm_s[neutral_mask]))

    # Step-to-step derivative jitter across whole trajectory
    raw_diff_rms = float(np.sqrt(np.mean(np.diff(raw_s) ** 2)))
    smooth_diff_rms = float(np.sqrt(np.mean(np.diff(sm_s) ** 2)))
    raw_jerk_rms = float(np.sqrt(np.mean(np.diff(raw_s, n=2) ** 2)))
    smooth_jerk_rms = float(np.sqrt(np.mean(np.diff(sm_s, n=2) ** 2)))

    # S-bend tracking (t in [5.5, 10.5])
    sbend_mask = (times_arr >= 5.5) & (times_arr <= 10.5)
    sbend_corr = float(np.corrcoef(gt_s[sbend_mask], sm_s[sbend_mask])[0, 1])
    sbend_lag_ms = _estimate_lag_ms(gt_s[sbend_mask], sm_s[sbend_mask], step_ms)

    # Real phyphox clips replay
    csv_files = sorted(REAL_DIR.glob("*.csv"))
    neu_arr = np.asarray(
        [s.as_vector() for s in load_phyphox_csv(next(f for f in csv_files if f.name.startswith("neutral_")))],
        dtype=np.float32,
    )
    real_cal = NeutralCalibrator()
    real_cal.fit(neu_arr[-150:])

    real_results = {}
    for f in csv_files:
        name = f.name.split("_2026")[0]
        arr = real_cal.transform(np.asarray([s.as_vector() for s in load_phyphox_csv(f)], dtype=np.float32))
        predictor.reset_filters()
        preds = []
        for idx, end in enumerate(range(WINDOW_SAMPLES, len(arr) + 1, stride)):
            preds.append(predictor.predict_smooth(arr[end - WINDOW_SAMPLES : end], timestamp=idx * 0.02))
        p_arr = np.asarray(preds, dtype=np.float32)
        tail = p_arr[-75:]
        real_results[name] = {
            "end_steer_median": round(float(np.median(tail[:, 0])), 4),
            "end_long_median": round(float(np.median(tail[:, 1])), 4),
            "peak_long_max": round(float(np.max(p_arr[:, 1])), 4),
            "peak_long_min": round(float(np.min(p_arr[:, 1])), 4),
            "steer_diff_rms": round(float(np.sqrt(np.mean(np.diff(tail[:, 0]) ** 2))), 5),
        }

    report = {
        "synthetic_trajectory": {
            "steer_mae_raw": round(float(np.mean(np.abs(raw_s - gt_s))), 4),
            "steer_mae_smooth": round(float(np.mean(np.abs(sm_s - gt_s))), 4),
            "long_mae_smooth": round(float(np.mean(np.abs(sm_l - gt_l))), 4),
            "steer_corr": round(float(np.corrcoef(gt_s, sm_s)[0, 1]), 4),
            "sbend_corr": round(sbend_corr, 4),
            "sbend_lag_ms": round(sbend_lag_ms, 1),
            "neutral_std_raw": round(raw_neutral_std, 5),
            "neutral_std_smooth": round(smooth_neutral_std, 5),
            "diff_rms_raw": round(raw_diff_rms, 5),
            "diff_rms_smooth": round(smooth_diff_rms, 5),
            "jerk_rms_raw": round(raw_jerk_rms, 5),
            "jerk_rms_smooth": round(smooth_jerk_rms, 5),
            "jerk_reduction_pct": round(100.0 * (1.0 - smooth_jerk_rms / max(raw_jerk_rms, 1e-9)), 1),
        },
        "pipeline_tick_latency_ms": {
            "mean": round(float(np.mean(tick_latencies_ms)), 4),
            "p95": round(float(np.percentile(tick_latencies_ms, 95)), 4),
            "max": round(float(np.max(tick_latencies_ms)), 4),
        },
        "real_clips": real_results,
    }

    (RESULTS_DIR / "smoothness_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(times_arr, gt_s, label="Ground Truth Steering", color="black", linewidth=1.8)
    axes[0].plot(times_arr, raw_s, label="Raw TFLite", color="#94a3b8", alpha=0.7, linewidth=1.0)
    axes[0].plot(times_arr, sm_s, label="One-Euro Smoothed", color="#2563eb", linewidth=1.6)
    axes[0].set_ylabel("Steering [-1, 1]")
    axes[0].set_title(
        f"Steering-Wheel Smoothness Verification (r={report['synthetic_trajectory']['steer_corr']}, "
        f"S-bend lag={sbend_lag_ms:.0f}ms, jerk -{report['synthetic_trajectory']['jerk_reduction_pct']}%)"
    )
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(times_arr, gt_l, label="Ground Truth Longitudinal", color="black", linewidth=1.8)
    axes[1].plot(times_arr, raw_l, label="Raw TFLite", color="#94a3b8", alpha=0.7, linewidth=1.0)
    axes[1].plot(times_arr, sm_l, label="One-Euro Smoothed", color="#dc2626", linewidth=1.6)
    axes[1].set_ylabel("Longitudinal [-1, 1]")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    axes[2].plot(times_arr[1:], np.abs(np.diff(raw_s)), label="|Δsteer| Raw", color="#94a3b8", alpha=0.7)
    axes[2].plot(times_arr[1:], np.abs(np.diff(sm_s)), label="|Δsteer| Smoothed", color="#16a34a", linewidth=1.3)
    axes[2].set_ylabel("Step Jitter")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(loc="upper right")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "smoothness_verification.png", dpi=150)
    plt.close(fig)
    return report


if __name__ == "__main__":
    res = run_verification()
    print(json.dumps(res, indent=2))
