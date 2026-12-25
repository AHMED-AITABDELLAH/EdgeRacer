"""Evaluate float32 vs. quantized 5-class pose TFLite models on the held-out test split."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vision_wheel.config import STATIC_POSE_CLASSES
from vision_wheel.ml.dataset_builder import DEFAULT_DATASET_PATH
from vision_wheel.ml.train_pose_model import (
    DEFAULT_F32_MODEL_PATH,
    DEFAULT_NORM_PATH,
    DEFAULT_QUANT_MODEL_PATH,
    TFLitePoseClassifier,
)


def _evaluate_model(
    name: str,
    model_path: Path,
    norm_path: Path,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, object]:
    clf = TFLitePoseClassifier(model_path=model_path, norm_path=norm_path)
    n_classes = len(STATIC_POSE_CLASSES)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    latencies: list[float] = []
    preds: list[int] = []

    for x, y_true in zip(X_test, y_test):
        probs = clf.predict_probs(x)
        y_pred = int(np.argmax(probs))
        preds.append(y_pred)
        cm[int(y_true), y_pred] += 1
        latencies.append(clf.last_latency_ms)

    preds_arr = np.array(preds, dtype=np.int64)
    acc = float((preds_arr == y_test).mean())
    size_kb = model_path.stat().st_size / 1024.0
    lat_arr = np.array(latencies, dtype=np.float32)

    print(f"\n=== {name} ({size_kb:.2f} KB) ===")
    print(f"  Test accuracy: {100.0 * acc:.2f}% ({int((preds_arr == y_test).sum())}/{len(y_test)})")
    print(
        f"  CPU latency:   median={np.median(lat_arr):.3f} ms | p95={np.percentile(lat_arr, 95):.3f} ms"
    )
    print("  Per-class metrics:")
    f1s: list[float] = []
    for i, cls_name in enumerate(STATIC_POSE_CLASSES):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        print(f"    {cls_name:12s}: P={prec:.3f} R={rec:.3f} F1={f1:.3f} (support={int(cm[i].sum())})")

    print("  Confusion matrix (rows=true, cols=pred):")
    header = "              " + " ".join(f"{c[:6]:>6s}" for c in STATIC_POSE_CLASSES)
    print(header)
    for i, cls_name in enumerate(STATIC_POSE_CLASSES):
        row_str = " ".join(f"{int(cm[i, j]):6d}" for j in range(n_classes))
        print(f"    {cls_name:10s} {row_str}")

    return {
        "accuracy": acc,
        "macro_f1": float(np.mean(f1s)),
        "size_kb": size_kb,
        "median_ms": float(np.median(lat_arr)),
        "confusion_matrix": cm,
    }


def main() -> None:
    with np.load(DEFAULT_DATASET_PATH, allow_pickle=False) as data:
        X_test = data["X_test"].astype(np.float32)
        y_test = data["y_test"].astype(np.int64)

    _evaluate_model("Float32 TFLite", DEFAULT_F32_MODEL_PATH, DEFAULT_NORM_PATH, X_test, y_test)
    _evaluate_model("Quantized TFLite", DEFAULT_QUANT_MODEL_PATH, DEFAULT_NORM_PATH, X_test, y_test)


if __name__ == "__main__":
    main()
