"""Compact 5-class 3D hand-pose MLP trainer, TFLite exporter, and runtime classifier."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from vision_wheel.config import MODELS_DIR, STATIC_POSE_CLASSES
from vision_wheel.messages import HandObservation
from vision_wheel.ml.dataset_builder import DEFAULT_DATASET_PATH
from vision_wheel.ml.features import FEATURE_DIM, extract_hand_features

DEFAULT_F32_MODEL_PATH = MODELS_DIR / "pose_mlp_v1_f32.tflite"
DEFAULT_QUANT_MODEL_PATH = MODELS_DIR / "pose_mlp_v1_quant.tflite"
DEFAULT_NORM_PATH = MODELS_DIR / "pose_normalization_v1.npz"


def _build_mlp(input_dim: int, num_classes: int) -> tf.keras.Model:
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,), name="pose_features"),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.15),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(0.10),
            tf.keras.layers.Dense(num_classes, activation="softmax", name="pose_probs"),
        ],
        name="vision_wheel_pose_mlp_v1",
    )


def _compute_class_weights(y_train: np.ndarray, num_classes: int) -> dict[int, float]:
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    total = float(len(y_train))
    weights: dict[int, float] = {}
    for cid in range(num_classes):
        if counts[cid] > 0:
            weights[cid] = total / (num_classes * counts[cid])
        else:
            weights[cid] = 1.0
    return weights


def _export_tflite(model: tf.keras.Model, path: Path, quantize: bool) -> int:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(tflite_bytes)
    return len(tflite_bytes)


def train_pose_model(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    f32_path: Path = DEFAULT_F32_MODEL_PATH,
    quant_path: Path = DEFAULT_QUANT_MODEL_PATH,
    norm_path: Path = DEFAULT_NORM_PATH,
    epochs: int = 40,
    batch_size: int = 64,
    seed: int = 42,
) -> dict[str, object]:
    """Train the 5-class pose MLP and export float32 + quantized TFLite models."""
    tf.keras.utils.set_random_seed(seed)

    with np.load(dataset_path, allow_pickle=False) as data:
        X_train = data["X_train"].astype(np.float32)
        y_train = data["y_train"].astype(np.int64)
        X_val = data["X_val"].astype(np.float32)
        y_val = data["y_val"].astype(np.int64)
        mean = data["mean"].astype(np.float32)
        std = data["std"].astype(np.float32)
        classes = tuple(str(c) for c in data["classes"])

    if classes != STATIC_POSE_CLASSES:
        raise ValueError(f"Expected classes {STATIC_POSE_CLASSES}, got {classes}")

    X_train_n = (X_train - mean) / std
    X_val_n = (X_val - mean) / std

    model = _build_mlp(X_train_n.shape[1], len(classes))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1.5e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    class_weights = _compute_class_weights(y_train, len(classes))
    callbacks: list[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
        ),
    ]

    history = model.fit(
        X_train_n,
        y_train,
        validation_data=(X_val_n, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=0,
    )

    val_loss, val_acc = model.evaluate(X_val_n, y_val, verbose=0)
    f32_bytes = _export_tflite(model, f32_path, quantize=False)
    quant_bytes = _export_tflite(model, quant_path, quantize=True)

    norm_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        norm_path,
        mean=mean,
        std=std,
        classes=np.array(classes),
        feature_dim=np.int32(X_train.shape[1]),
    )

    return {
        "epochs_run": len(history.history["loss"]),
        "val_loss": float(val_loss),
        "val_acc": float(val_acc),
        "f32_path": str(f32_path),
        "f32_kb": f32_bytes / 1024.0,
        "quant_path": str(quant_path),
        "quant_kb": quant_bytes / 1024.0,
        "norm_path": str(norm_path),
        "class_weights": class_weights,
    }


class TFLitePoseClassifier:
    """Fast runtime TFLite classifier for the 5 per-hand static pose classes."""

    def __init__(
        self,
        model_path: Path = DEFAULT_QUANT_MODEL_PATH,
        norm_path: Path = DEFAULT_NORM_PATH,
    ) -> None:
        self.interpreter = tf.lite.Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()
        self._in_idx = self.interpreter.get_input_details()[0]["index"]
        self._out_idx = self.interpreter.get_output_details()[0]["index"]

        with np.load(norm_path, allow_pickle=False) as data:
            self.mean = data["mean"].astype(np.float32)
            self.std = data["std"].astype(np.float32)
            self.classes = tuple(str(c) for c in data["classes"])

        if len(self.mean) != FEATURE_DIM:
            raise ValueError(f"Expected feature_dim={FEATURE_DIM}, got {len(self.mean)}")
        self.last_latency_ms: float = 0.0

    def predict_probs(self, features: np.ndarray) -> np.ndarray:
        """Return class probability vector ``(5,)`` for a single 77-D feature vector."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.shape != (FEATURE_DIM,):
            raise ValueError(f"Expected shape ({FEATURE_DIM},), got {arr.shape}")
        normed = ((arr - self.mean) / self.std)[None, ...]
        t0 = time.perf_counter()
        self.interpreter.set_tensor(self._in_idx, normed)
        self.interpreter.invoke()
        probs = self.interpreter.get_tensor(self._out_idx)[0].astype(np.float32)
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        return probs

    def predict_hand(self, hand: HandObservation) -> tuple[str, float, np.ndarray]:
        """Return ``(predicted_label, confidence, probs)`` for a HandObservation."""
        probs = self.predict_probs(extract_hand_features(hand))
        best_idx = int(np.argmax(probs))
        return self.classes[best_idx], float(probs[best_idx]), probs


def main() -> None:
    report = train_pose_model()
    print(f"Trained vision_wheel pose MLP ({report['epochs_run']} epochs)")
    print(f"  Val loss: {report['val_loss']:.4f} | Val acc: {100.0 * report['val_acc']:.2f}%")
    print(f"  Float32 TFLite: {report['f32_path']} ({report['f32_kb']:.2f} KB)")
    print(f"  Quant   TFLite: {report['quant_path']} ({report['quant_kb']:.2f} KB)")
    print(f"  Norm stats:     {report['norm_path']}")


if __name__ == "__main__":
    main()
