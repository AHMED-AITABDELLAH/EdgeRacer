"""Evaluate the trained motion model on real phyphox clips and synthetic smoothness."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from edge_node.preprocessing.calibration import NeutralCalibrator
from iot_device.sensor_client.acquisition import load_phyphox_csv
from ml.data_generation.physics_simulator import SimulatorParams, generate_recording
from shared.config import PROJECT_ROOT, WINDOW_SAMPLES

MODELS_DIR = PROJECT_ROOT / "ml" / "models"
REAL_DIR = PROJECT_ROOT / "ml" / "datasets" / "raw" / "real"
RESULTS_DIR = PROJECT_ROOT / "ml" / "evaluation" / "results"


def predict_sequence(
    model: tf.keras.Model,
    mean: np.ndarray,
    std: np.ndarray,
    samples: np.ndarray,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Run sliding-window inference across a continuous ``(N, 6)`` recording."""
    indices = list(range(WINDOW_SAMPLES, len(samples) + 1, stride))
    windows = np.stack([samples[i - WINDOW_SAMPLES : i] for i in indices], axis=0)
    normed = ((windows - mean) / std).astype(np.float32)
    preds = model.predict(normed, batch_size=256, verbose=0)
    return np.asarray(indices, dtype=np.int32), preds


def evaluate_real_clips(
    model_path: Path = MODELS_DIR / "motion_cnn_v2.keras",
    norm_path: Path = MODELS_DIR / "motion_normalization_v2.npz",
) -> dict[str, dict[str, float]]:
    model = tf.keras.models.load_model(model_path, compile=False)
    with np.load(norm_path, allow_pickle=False) as data:
        mean = data["mean"].astype(np.float32)
        std = data["std"].astype(np.float32)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, float]] = {}

    fig, axes = plt.subplots(3, 3, figsize=(14, 10), sharex=False, sharey=True)
    axes_flat = axes.flatten()

    csv_files = sorted(REAL_DIR.glob("*.csv"))
    # Fit session neutral calibrator from the neutral clip's steady hold (simulating startup calibration)
    neutral_files = [f for f in csv_files if f.name.startswith("neutral_")]
    cal = NeutralCalibrator()
    if neutral_files:
        neu_aligned = load_phyphox_csv(neutral_files[0], sample_rate_hz=100)
        neu_arr = np.asarray([s.as_vector() for s in neu_aligned], dtype=np.float32)
        cal.fit(neu_arr[-200:])

    for idx, csv_file in enumerate(csv_files):
        label = csv_file.name.split("_2026")[0]
        aligned = load_phyphox_csv(csv_file, sample_rate_hz=100)
        arr = np.asarray([s.as_vector() for s in aligned], dtype=np.float32)
        if not cal.is_calibrated:
            cal.fit(arr[:50])
        cal_arr = cal.transform(arr)

        step_idx, preds = predict_sequence(model, mean, std, cal_arr, stride=2)
        t_sec = step_idx / 100.0

        # Final 1.5 seconds hold median
        tail_mask = t_sec >= (t_sec[-1] - 1.5)
        steer_hold = float(np.median(preds[tail_mask, 0]))
        long_hold = float(np.median(preds[tail_mask, 1]))
        steer_jitter = float(np.mean(np.abs(np.diff(preds[tail_mask, 0]))))
        long_jitter = float(np.mean(np.abs(np.diff(preds[tail_mask, 1]))))

        summary[label] = {
            "steer_hold": round(steer_hold, 4),
            "long_hold": round(long_hold, 4),
            "steer_jitter": round(steer_jitter, 4),
            "long_jitter": round(long_jitter, 4),
        }

        if idx < len(axes_flat):
            ax = axes_flat[idx]
            ax.plot(t_sec, preds[:, 0], label="steering", linewidth=1.6)
            ax.plot(t_sec, preds[:, 1], label="longitudinal", linewidth=1.6)
            ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
            ax.set_ylim(-1.1, 1.1)
            ax.set_title(f"{label}\nend=({steer_hold:+.2f}, {long_hold:+.2f})")
            ax.grid(alpha=0.3)
            if idx == 0:
                ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("Real Phyphox Clips — Calibrated Continuous AI Predictions", fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "real_clips_predictions.png", dpi=140)
    plt.close(fig)

    # Also evaluate smoothness on a synthetic continuous S-curve recording
    syn_x, syn_y, _ = generate_recording(seed=999, params=SimulatorParams(duration_s=30.0))
    step_idx, syn_preds = predict_sequence(model, mean, std, syn_x, stride=2)
    syn_gt = syn_y[step_idx - 1]
    syn_steer_mae = float(np.mean(np.abs(syn_preds[:, 0] - syn_gt[:, 0])))
    syn_long_mae = float(np.mean(np.abs(syn_preds[:, 1] - syn_gt[:, 1])))

    fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    t_syn = step_idx / 100.0
    ax1.plot(t_syn, syn_gt[:, 0], label="target steering", alpha=0.8)
    ax1.plot(t_syn, syn_preds[:, 0], label="predicted steering", alpha=0.9)
    ax1.set_ylabel("Steering [-1, 1]")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(t_syn, syn_gt[:, 1], label="target longitudinal", alpha=0.8)
    ax2.plot(t_syn, syn_preds[:, 1], label="predicted longitudinal", alpha=0.9)
    ax2.set_ylabel("Longitudinal [-1, 1]")
    ax2.set_xlabel("Time (s)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig2.suptitle(f"Continuous Trajectory Tracking (steer MAE={syn_steer_mae:.3f}, long MAE={syn_long_mae:.3f})")
    fig2.tight_layout()
    fig2.savefig(RESULTS_DIR / "synthetic_tracking.png", dpi=140)
    plt.close(fig2)

    (RESULTS_DIR / "real_clips_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Real phyphox clip evaluation:")
    for k, v in summary.items():
        print(f"  {k:18s} -> steer={v['steer_hold']:+.3f}, long={v['long_hold']:+.3f}, jitter=({v['steer_jitter']:.4f}, {v['long_jitter']:.4f})")
    return summary


if __name__ == "__main__":
    evaluate_real_clips()
