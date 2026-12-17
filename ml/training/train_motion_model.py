"""Train a compact, TFLite-friendly 1D CNN for PD steering (angle + velocity) & longitudinal control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from ml.preprocessing.dataset_builder import DEFAULT_OUTPUT as DEFAULT_DATASET
from shared.config import PROJECT_ROOT, SENSOR_CHANNELS, WINDOW_SAMPLES

MODELS_DIR = PROJECT_ROOT / "ml" / "models"
RESULTS_DIR = PROJECT_ROOT / "ml" / "evaluation" / "results"


def build_motion_cnn(window_size: int = WINDOW_SAMPLES, n_channels: int = 6) -> tf.keras.Model:
    """Compact temporal-order-preserving 1D CNN with three continuous tanh outputs.

    Outputs: ``[steering_angle, longitudinal, steering_velocity]`` in ``[-1, 1]``.
    Preserves temporal ordering via strided Conv1D layers so the network captures
    both steady gravity tilt (angle) and instantaneous wrist rotation (velocity).
    """
    inputs = tf.keras.Input(shape=(window_size, n_channels), name="imu_window")

    x = tf.keras.layers.Conv1D(24, kernel_size=5, strides=2, padding="same", use_bias=False)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    x = tf.keras.layers.Conv1D(32, kernel_size=5, strides=2, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    x = tf.keras.layers.Conv1D(48, kernel_size=3, strides=2, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    x = tf.keras.layers.Conv1D(48, kernel_size=3, strides=2, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dropout(0.15)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    outputs = tf.keras.layers.Dense(3, activation="tanh", name="controls")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="edgeracer_motion_cnn_v2")


def train(
    dataset_path: Path = DEFAULT_DATASET,
    epochs: int = 35,
    batch_size: int = 128,
    seed: int = 42,
) -> dict[str, float]:
    tf.keras.utils.set_random_seed(seed)

    with np.load(dataset_path, allow_pickle=False) as data:
        x_train = data["X_train"]
        y_train = data["y_train"]
        x_val = data["X_val"]
        y_val = data["y_val"]
        x_test = data["X_test"]
        y_test = data["y_test"]
        combo_test = data["combo_test"]
        mean = data["mean"]
        std = data["std"]

    model = build_motion_cnn(window_size=x_train.shape[1], n_channels=x_train.shape[2])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.Huber(delta=0.12),
        metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")],
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = MODELS_DIR / "motion_cnn_v2.keras"
    norm_path = MODELS_DIR / "motion_normalization_v2.npz"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    np.savez(
        norm_path,
        mean=mean,
        std=std,
        channels=np.array(SENSOR_CHANNELS),
    )

    preds = model.predict(x_test, batch_size=256, verbose=0)
    err = preds - y_test
    steer_mae = float(np.mean(np.abs(err[:, 0])))
    long_mae = float(np.mean(np.abs(err[:, 1])))
    vel_mae = float(np.mean(np.abs(err[:, 2])))
    steer_rmse = float(np.sqrt(np.mean(err[:, 0] ** 2)))
    long_rmse = float(np.sqrt(np.mean(err[:, 1] ** 2)))
    vel_rmse = float(np.sqrt(np.mean(err[:, 2] ** 2)))

    per_combo: dict[str, dict[str, float]] = {}
    for combo in sorted(set(combo_test.tolist())):
        mask = combo_test == combo
        per_combo[combo] = {
            "count": int(mask.sum()),
            "steer_mae": float(np.mean(np.abs(err[mask, 0]))),
            "long_mae": float(np.mean(np.abs(err[mask, 1]))),
            "vel_mae": float(np.mean(np.abs(err[mask, 2]))),
        }

    metrics = {
        "params": int(model.count_params()),
        "epochs_ran": len(history.history["loss"]),
        "test_steer_mae": steer_mae,
        "test_long_mae": long_mae,
        "test_vel_mae": vel_mae,
        "test_steer_rmse": steer_rmse,
        "test_long_rmse": long_rmse,
        "test_vel_rmse": vel_rmse,
        "per_combination": per_combo,
    }
    (RESULTS_DIR / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"Test MAE -> steering: {steer_mae:.4f}, longitudinal: {long_mae:.4f}, velocity: {vel_mae:.4f} | "
        f"RMSE -> steering: {steer_rmse:.4f}, longitudinal: {long_rmse:.4f}, velocity: {vel_rmse:.4f}"
    )
    return {
        "test_steer_mae": steer_mae,
        "test_long_mae": long_mae,
        "test_vel_mae": vel_mae,
        "test_steer_rmse": steer_rmse,
        "test_long_rmse": long_rmse,
        "test_vel_rmse": vel_rmse,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(dataset_path=args.dataset, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
