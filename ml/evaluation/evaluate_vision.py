"""Evaluate and compare Geometric Baseline vs Quantized TFLite MLP on held-out synthetic sessions."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from edge_node.preprocessing.landmarks import normalize_landmarks
from edge_node.vision_inference.classifier import (
    DEFAULT_VISION_NORM_PATH,
    DEFAULT_VISION_TFLITE_PATH,
    GeometricGestureClassifier,
    TFLiteGestureClassifier,
)
from ml.data_generation.vision_simulator import generate_static_session
from ml.preprocessing.vision_dataset_builder import DEFAULT_VISION_DATASET
from shared.config import PROJECT_ROOT, STATIC_GESTURES

RESULTS_DIR = PROJECT_ROOT / "ml" / "evaluation" / "results"


def _measure_false_activations_per_min(
    classifier: GeometricGestureClassifier | TFLiteGestureClassifier,
    n_sessions: int = 20,
    frames_per_session: int = 90,
    fps: float = 30.0,
    confidence_threshold: float = 0.75,
) -> dict[str, float]:
    """Measure raw frame false-positive rate and debounced (4-of-5) false activations/min on NONE sessions."""
    total_frames = 0
    raw_false_frames = 0
    debounced_false_events = 0

    for s in range(n_sessions):
        frames = generate_static_session(
            session_id=9000 + s,
            label="NONE",
            n_frames=frames_per_session,
            fps=fps,
            seed=9000 + s,
            handedness="Right" if s % 2 == 0 else "Left",
        )
        recent: list[str] = []
        armed = True
        for msg, _ in frames:
            total_frames += 1
            norm_pts = normalize_landmarks(msg.landmarks, handedness=msg.handedness, mirror_left=True)
            probs = classifier.predict_probs_normalized(norm_pts)
            idx = int(np.argmax(probs))
            pred = STATIC_GESTURES[idx] if float(probs[idx]) >= confidence_threshold else "NONE"
            if pred != "NONE":
                raw_false_frames += 1
            recent.append(pred)
            if len(recent) > 5:
                recent.pop(0)
            if pred == "NONE" and recent.count("NONE") >= 3:
                armed = True
            elif armed and pred != "NONE" and recent.count(pred) >= 4:
                debounced_false_events += 1
                armed = False

    minutes = (total_frames / fps) / 60.0
    return {
        "total_none_frames": total_frames,
        "raw_false_frame_rate": round(raw_false_frames / max(1, total_frames), 5),
        "debounced_false_activations": debounced_false_events,
        "false_activations_per_min": round(debounced_false_events / max(1e-6, minutes), 3),
    }


def evaluate_vision_models(
    dataset_path: Path = DEFAULT_VISION_DATASET,
    tflite_path: Path = DEFAULT_VISION_TFLITE_PATH,
    norm_path: Path = DEFAULT_VISION_NORM_PATH,
) -> dict[str, Any]:
    with np.load(dataset_path, allow_pickle=False) as data:
        x_test_raw = data["X_test_raw"].astype(np.float32)
        y_test = data["y_test"].astype(np.int32)

    geo = GeometricGestureClassifier()
    mlp = TFLiteGestureClassifier(model_path=tflite_path, norm_path=norm_path)

    def _eval_one(name: str, clf: GeometricGestureClassifier | TFLiteGestureClassifier) -> dict[str, Any]:
        preds = np.empty(len(x_test_raw), dtype=np.int32)
        latencies = []
        for i in range(len(x_test_raw)):
            t0 = time.perf_counter()
            probs = clf.predict_probs_normalized(x_test_raw[i].reshape(21, 3))
            latencies.append((time.perf_counter() - t0) * 1000.0)
            preds[i] = int(np.argmax(probs))

        rep = classification_report(
            y_test,
            preds,
            target_names=list(STATIC_GESTURES),
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(y_test, preds, labels=list(range(len(STATIC_GESTURES))))
        fa = _measure_false_activations_per_min(clf)
        return {
            "name": name,
            "accuracy": round(float(rep["accuracy"]), 5),
            "macro_f1": round(float(rep["macro avg"]["f1-score"]), 5),
            "per_class": {
                cls: {
                    "precision": round(float(rep[cls]["precision"]), 4),
                    "recall": round(float(rep[cls]["recall"]), 4),
                    "f1": round(float(rep[cls]["f1-score"]), 4),
                }
                for cls in STATIC_GESTURES
            },
            "confusion_matrix": cm.tolist(),
            "mean_latency_ms": round(float(np.mean(latencies)), 4),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 4),
            "false_activation_probe": fa,
        }

    geo_res = _eval_one("geometric_baseline", geo)
    mlp_res = _eval_one("tflite_mlp_quant", mlp)
    mlp_res["model_size_kb"] = round(tflite_path.stat().st_size / 1024.0, 2)
    geo_res["model_size_kb"] = 0.0

    selected = "tflite_mlp_quant" if mlp_res["macro_f1"] >= geo_res["macro_f1"] else "geometric_baseline"
    report = {
        "selected_model": selected,
        "classes": list(STATIC_GESTURES),
        "geometric_baseline": geo_res,
        "tflite_mlp_quant": mlp_res,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "vision_evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Plot side-by-side confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, res, title in (
        (axes[0], geo_res, f"Geometric Baseline (F1={geo_res['macro_f1']:.3f})"),
        (axes[1], mlp_res, f"Quantized TFLite MLP (F1={mlp_res['macro_f1']:.3f})"),
    ):
        cm = np.asarray(res["confusion_matrix"], dtype=np.int32)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title)
        ax.set_xticks(range(len(STATIC_GESTURES)))
        ax.set_yticks(range(len(STATIC_GESTURES)))
        ax.set_xticklabels(STATIC_GESTURES, rotation=30, ha="right", fontsize=8)
        ax.set_yticklabels(STATIC_GESTURES, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", color="white" if cm[r, c] > cm.max() * 0.5 else "black", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Step 7.3 Static Gesture Evaluation (Held-Out Synthetic Sessions)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "vision_confusion_matrix.png", dpi=140)
    plt.close(fig)

    print(f"Selected model: {selected}")
    print(f"  Geometric Baseline -> acc={geo_res['accuracy']:.4f}, macro_f1={geo_res['macro_f1']:.4f}, lat={geo_res['mean_latency_ms']:.4f}ms, FA/min={geo_res['false_activation_probe']['false_activations_per_min']}")
    print(f"  TFLite Quant MLP   -> acc={mlp_res['accuracy']:.4f}, macro_f1={mlp_res['macro_f1']:.4f}, lat={mlp_res['mean_latency_ms']:.4f}ms, size={mlp_res['model_size_kb']}KB, FA/min={mlp_res['false_activation_probe']['false_activations_per_min']}")
    return report


if __name__ == "__main__":
    evaluate_vision_models()
