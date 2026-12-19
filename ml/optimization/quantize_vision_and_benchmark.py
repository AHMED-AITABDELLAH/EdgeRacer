"""Export vision MLP to TFLite (Float32 & Dynamic-Range Quantized) and benchmark size, accuracy, and latency."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score

from ml.preprocessing.vision_dataset_builder import DEFAULT_VISION_DATASET
from shared.config import PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "ml" / "models"
RESULTS_DIR = PROJECT_ROOT / "ml" / "evaluation" / "results"


def _benchmark_tflite(
    tflite_path: Path,
    x_test: np.ndarray,
    y_test: np.ndarray,
    n_latency_runs: int = 300,
) -> dict[str, float]:
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_idx = interpreter.get_input_details()[0]["index"]
    out_idx = interpreter.get_output_details()[0]["index"]

    preds = np.empty(len(x_test), dtype=np.int32)
    for i in range(len(x_test)):
        interpreter.set_tensor(in_idx, x_test[i : i + 1])
        interpreter.invoke()
        preds[i] = int(np.argmax(interpreter.get_tensor(out_idx)[0]))

    acc = float(np.mean(preds == y_test))
    macro_f1 = float(f1_score(y_test, preds, average="macro"))

    sample = x_test[0:1]
    for _ in range(20):
        interpreter.set_tensor(in_idx, sample)
        interpreter.invoke()

    latencies_ms = []
    for _ in range(n_latency_runs):
        t0 = time.perf_counter()
        interpreter.set_tensor(in_idx, sample)
        interpreter.invoke()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "size_kb": round(tflite_path.stat().st_size / 1024.0, 2),
        "accuracy": round(acc, 5),
        "macro_f1": round(macro_f1, 5),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 4),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 4),
    }


def optimize_and_benchmark_vision(
    keras_path: Path = MODELS_DIR / "vision_mlp_v1.keras",
    dataset_path: Path = DEFAULT_VISION_DATASET,
) -> dict[str, dict[str, float]]:
    model = tf.keras.models.load_model(keras_path, compile=False)
    with np.load(dataset_path, allow_pickle=False) as data:
        x_test = data["X_test"].astype(np.float32)
        y_test = data["y_test"].astype(np.int32)

    sample = x_test[0:1]
    for _ in range(10):
        _ = model(sample, training=False)
    keras_lat = []
    for _ in range(100):
        t0 = time.perf_counter()
        _ = model(sample, training=False).numpy()
        keras_lat.append((time.perf_counter() - t0) * 1000.0)
    keras_preds = np.argmax(model.predict(x_test, batch_size=256, verbose=0), axis=1)

    converter_f32 = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_f32_path = MODELS_DIR / "vision_mlp_v1_f32.tflite"
    tflite_f32_path.write_bytes(converter_f32.convert())

    converter_q = tf.lite.TFLiteConverter.from_keras_model(model)
    converter_q.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_q_path = MODELS_DIR / "vision_mlp_v1_quant.tflite"
    tflite_q_path.write_bytes(converter_q.convert())

    report = {
        "keras_fp32": {
            "size_kb": round(keras_path.stat().st_size / 1024.0, 2),
            "accuracy": round(float(np.mean(keras_preds == y_test)), 5),
            "macro_f1": round(float(f1_score(y_test, keras_preds, average="macro")), 5),
            "mean_latency_ms": round(float(np.mean(keras_lat)), 4),
            "p95_latency_ms": round(float(np.percentile(keras_lat, 95)), 4),
        },
        "tflite_fp32": _benchmark_tflite(tflite_f32_path, x_test, y_test),
        "tflite_quant": _benchmark_tflite(tflite_q_path, x_test, y_test),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "vision_optimization_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Vision Optimization & Quantization Benchmark:")
    for name, stats in report.items():
        print(f"  {name:14s} -> {stats}")
    return report


if __name__ == "__main__":
    optimize_and_benchmark_vision()
