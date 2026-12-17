"""Build a leakage-safe, physics-grounded regression dataset for smooth motion control."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ml.data_generation.physics_simulator import SimulatorParams, combo_label, generate_recording
from shared.config import PROJECT_ROOT, SAMPLE_RATE_HZ, SENSOR_CHANNELS, WINDOW_SAMPLES

PROCESSED_DIR = PROJECT_ROOT / "ml" / "datasets" / "processed"
DEFAULT_OUTPUT = PROCESSED_DIR / "motion_dataset_v2.npz"


def extract_windows(
    sensor_data: np.ndarray,
    targets: np.ndarray,
    window_size: int = WINDOW_SAMPLES,
    stride: int = 10,
    target_tail_samples: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice a recording into overlapping ``(window_size, 6)`` windows.

    The target is the mean over the final ``target_tail_samples`` (10 ms at 100 Hz)
    so the model predicts the instantaneous control intent with zero averaging lag.
    """
    n = len(sensor_data)
    if n < window_size:
        raise ValueError(f"Recording length {n} < window_size {window_size}")

    starts = range(0, n - window_size + 1, stride)
    x_list = []
    y_list = []
    for s in starts:
        e = s + window_size
        x_list.append(sensor_data[s:e])
        y_list.append(targets[e - target_tail_samples : e].mean(axis=0))

    x_arr = np.asarray(x_list, dtype=np.float32)
    y_arr = np.asarray(y_list, dtype=np.float32)
    combos = combo_label(y_arr[:, 0], y_arr[:, 1])
    return x_arr, y_arr, combos


def build_dataset(
    n_recordings: int = 40,
    train_count: int = 28,
    val_count: int = 6,
    seed: int = 42,
    stride: int = 10,
    output_path: Path = DEFAULT_OUTPUT,
) -> Path:
    """Generate recordings, split strictly by recording ID, normalize on train only, and save."""
    if train_count + val_count >= n_recordings:
        raise ValueError("train_count + val_count must leave at least 1 test recording")

    rng = np.random.default_rng(seed)
    rec_ids = np.arange(n_recordings)
    rng.shuffle(rec_ids)

    train_ids = set(rec_ids[:train_count].tolist())
    val_ids = set(rec_ids[train_count : train_count + val_count].tolist())
    test_ids = set(rec_ids[train_count + val_count :].tolist())

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    splits: dict[str, dict[str, list[np.ndarray]]] = {
        name: {"x": [], "y": [], "rec": [], "combo": []}
        for name in ("train", "val", "test")
    }

    params = SimulatorParams(sample_rate_hz=SAMPLE_RATE_HZ, duration_s=60.0)
    for rec_id in range(n_recordings):
        sensor, targets, _ = generate_recording(seed=seed * 100 + rec_id, params=params, calibrated_frame=True)
        x_w, y_w, c_w = extract_windows(sensor, targets, window_size=WINDOW_SAMPLES, stride=stride)
        split_name = "train" if rec_id in train_ids else "val" if rec_id in val_ids else "test"
        splits[split_name]["x"].append(x_w)
        splits[split_name]["y"].append(y_w)
        splits[split_name]["rec"].append(np.full(len(x_w), rec_id, dtype=np.int32))
        splits[split_name]["combo"].append(c_w)

    x_train = np.concatenate(splits["train"]["x"], axis=0)
    y_train = np.concatenate(splits["train"]["y"], axis=0)
    rec_train = np.concatenate(splits["train"]["rec"], axis=0)
    combo_train = np.concatenate(splits["train"]["combo"], axis=0)

    # Exact physical left-right mirror augmentation on training split only:
    # Negating steering flips gyro_x (yaw), gyro_z (roll), accel_y (lateral gravity),
    # and both steering angle (col 0) and steering velocity (col 2).
    x_mirror = x_train.copy()
    x_mirror[:, :, 0] *= -1.0  # gyro_x
    x_mirror[:, :, 2] *= -1.0  # gyro_z
    x_mirror[:, :, 4] *= -1.0  # accel_y
    y_mirror = y_train.copy()
    y_mirror[:, 0] *= -1.0
    y_mirror[:, 2] *= -1.0
    combo_mirror = combo_label(y_mirror[:, 0], y_mirror[:, 1])

    x_train = np.concatenate([x_train, x_mirror], axis=0)
    y_train = np.concatenate([y_train, y_mirror], axis=0)
    rec_train = np.concatenate([rec_train, rec_train], axis=0)
    combo_train = np.concatenate([combo_train, combo_mirror], axis=0)

    x_val = np.concatenate(splits["val"]["x"], axis=0)
    y_val = np.concatenate(splits["val"]["y"], axis=0)
    rec_val = np.concatenate(splits["val"]["rec"], axis=0)
    combo_val = np.concatenate(splits["val"]["combo"], axis=0)

    x_test = np.concatenate(splits["test"]["x"], axis=0)
    y_test = np.concatenate(splits["test"]["y"], axis=0)
    rec_test = np.concatenate(splits["test"]["rec"], axis=0)
    combo_test = np.concatenate(splits["test"]["combo"], axis=0)

    # Compute normalization statistics strictly from training recordings
    mean = x_train.mean(axis=(0, 1)).astype(np.float32)
    std = np.maximum(x_train.std(axis=(0, 1)), 1e-6).astype(np.float32)

    x_train_norm = ((x_train - mean) / std).astype(np.float32)
    x_val_norm = ((x_val - mean) / std).astype(np.float32)
    x_test_norm = ((x_test - mean) / std).astype(np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        X_train=x_train_norm,
        y_train=y_train,
        rec_train=rec_train,
        combo_train=combo_train.astype(str),
        X_val=x_val_norm,
        y_val=y_val,
        rec_val=rec_val,
        combo_val=combo_val.astype(str),
        X_test=x_test_norm,
        y_test=y_test,
        rec_test=rec_test,
        combo_test=combo_test.astype(str),
        mean=mean,
        std=std,
        channels=np.array(SENSOR_CHANNELS),
    )
    print(
        f"Saved dataset to {output_path}: "
        f"train={len(x_train_norm)} ({len(train_ids)} recs), "
        f"val={len(x_val_norm)} ({len(val_ids)} recs), "
        f"test={len(x_test_norm)} ({len(test_ids)} recs)"
    )
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=int, default=40)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build_dataset(
        n_recordings=args.recordings,
        stride=args.stride,
        seed=args.seed,
        output_path=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
