"""Export TFLite models (Float32 & Dynamic-Range Quantized) and benchmark size, accuracy, and CPU latency."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from ml.preprocessing.dataset_builder import DEFAULT_OUTPUT as DEFAULT_DATASET
from shared.config import PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "ml" / "models"
RESULTS_DIR = PROJECT_ROOT / "ml" / "evaluation" / "results"


def _benchmark_tflite(tflite_path: Path, x_test: np.ndarray, y_test: np.ndarray, n_latency_runs: int = 300) -> dict[str, float]:
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_details = interpreter.get_input_details()[0]
    out_details = interpreter.get_output_details()[0]
    n_out = int(y_test.shape[1])

    preds = np.empty((len(x_test), n_out), dtype=np.float32)
    for i in range(len(x_test)):
        interpreter.set_tensor(in_details["index"], x_test[i : i + 1])
        interpreter.invoke()
        preds[i] = interpreter.get_tensor(out_details["index"])[0]

    err = preds - y_test
    steer_mae = float(np.mean(np.abs(err[:, 0])))
    long_mae = float(np.mean(np.abs(err[:, 1])))
    vel_mae = float(np.mean(np.abs(err[:, 2]))) if n_out >= 3 else 0.0

    sample = x_test[0:1]
    for _ in range(20):
        interpreter.set_tensor(in_details["index"], sample)
        interpreter.invoke()

    latencies_ms = []
    for _ in range(n_latency_runs):
        t0 = time.perf_counter()
        interpreter.set_tensor(in_details["index"], sample)
        interpreter.invoke()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "size_kb": round(tflite_path.stat().st_size / 1024.0, 2),
        "steer_mae": round(steer_mae, 5),
        "long_mae": round(long_mae, 5),
        "vel_mae": round(vel_mae, 5),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 4),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 4),
    }


def optimize_and_benchmark(
    keras_path: Path = MODELS_DIR / "motion_cnn_v2.keras",
    dataset_path: Path = DEFAULT_DATASET,
) -> dict[str, dict[str, float]]:
    model = tf.keras.models.load_model(keras_path, compile=False)
    with np.load(dataset_path, allow_pickle=False) as data:
        x_test = data["X_test"].astype(np.float32)
        y_test = data["y_test"].astype(np.float32)

    sample = x_test[0:1]
    for _ in range(10):
        _ = model(sample, training=False)
    keras_lat = []
    for _ in range(100):
        t0 = time.perf_counter()
        _ = model(sample, training=False).numpy()
        keras_lat.append((time.perf_counter() - t0) * 1000.0)
    keras_preds = model.predict(x_test, batch_size=256, verbose=0)
    keras_err = keras_preds - y_test

    converter_f32 = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_f32_path = MODELS_DIR / "motion_cnn_v2_f32.tflite"
    tflite_f32_path.write_bytes(converter_f32.convert())

    converter_q = tf.lite.TFLiteConverter.from_keras_model(model)
    converter_q.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_q_path = MODELS_DIR / "motion_cnn_v2_quant.tflite"
    tflite_q_path.write_bytes(converter_q.convert())

    report = {
        "keras_fp32": {
            "size_kb": round(keras_path.stat().st_size / 1024.0, 2),
            "steer_mae": round(float(np.mean(np.abs(keras_err[:, 0]))), 5),
            "long_mae": round(float(np.mean(np.abs(keras_err[:, 1]))), 5),
            "vel_mae": round(float(np.mean(np.abs(keras_err[:, 2]))), 5) if y_test.shape[1] >= 3 else 0.0,
            "mean_latency_ms": round(float(np.mean(keras_lat)), 4),
            "p95_latency_ms": round(float(np.percentile(keras_lat, 95)), 4),
        },
        "tflite_fp32": _benchmark_tflite(tflite_f32_path, x_test, y_test),
        "tflite_quant": _benchmark_tflite(tflite_q_path, x_test, y_test),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "optimization_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Optimization & Quantization Benchmark:")
    for name, stats in report.items():
        print(f"  {name:14s} -> {stats}")
    return report


if __name__ == "__main__":
    optimize_and_benchmark()
