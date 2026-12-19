"""Train a compact MLP static hand-gesture classifier on normalized synthetic landmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from ml.preprocessing.vision_dataset_builder import DEFAULT_VISION_DATASET
from shared.config import LANDMARK_FEATURE_DIM, PROJECT_ROOT, STATIC_GESTURES

MODELS_DIR = PROJECT_ROOT / "ml" / "models"
RESULTS_DIR = PROJECT_ROOT / "ml" / "evaluation" / "results"


def build_vision_mlp(
    input_dim: int = LANDMARK_FEATURE_DIM,
    num_classes: int = len(STATIC_GESTURES),
) -> tf.keras.Model:
    """Compact TFLite-friendly MLP for 5-class static hand-pose classification."""
    inputs = tf.keras.Input(shape=(input_dim,), name="normalized_landmarks")
    x = tf.keras.layers.Dense(64, activation="relu")(inputs)
    x = tf.keras.layers.Dropout(0.15)(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="gesture_probs")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="edgeracer_vision_mlp_v1")


def train_vision_model(
    dataset_path: Path = DEFAULT_VISION_DATASET,
    epochs: int = 40,
    batch_size: int = 64,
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
        mean = data["mean"]
        std = data["std"]
        classes = data["classes"]

    model = build_vision_mlp(input_dim=int(x_train.shape[1]), num_classes=len(classes))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = MODELS_DIR / "vision_mlp_v1.keras"
    norm_path = MODELS_DIR / "vision_normalization_v1.npz"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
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

    np.savez(norm_path, mean=mean, std=std, classes=classes)

    probs = model.predict(x_test, batch_size=256, verbose=0)
    preds = np.argmax(probs, axis=1)
    test_acc = float(np.mean(preds == y_test))

    metrics = {
        "params": int(model.count_params()),
        "epochs_ran": len(history.history["loss"]),
        "val_accuracy": float(max(history.history["val_accuracy"])),
        "test_accuracy": test_acc,
    }
    (RESULTS_DIR / "vision_training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Vision MLP trained: params={metrics['params']}, test_accuracy={test_acc:.4f}")
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_VISION_DATASET)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_vision_model(dataset_path=args.dataset, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
