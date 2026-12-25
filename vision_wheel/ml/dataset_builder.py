"""Leak-free per-hand 5-class dataset builder with L/R mirroring augmentation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vision_wheel.capture.two_hand_source import load_two_hand_csv
from vision_wheel.config import DATASETS_DIR, RAW_RECORDINGS_DIR, STATIC_POSE_CLASSES
from vision_wheel.ml.features import (
    FEATURE_DIM,
    extract_hand_features_from_array,
    mirror_hand_landmarks,
)

# Maps recorded gesture clip labels -> per-hand static pose class
CLIP_LABEL_TO_POSE: dict[str, str] = {
    "FIST": "FIST",
    "STEER": "FIST",
    "CROSS_SPIN": "FIST",
    "INDEX_ACCEL": "INDEX_ACCEL",
    "PINKY_BRAKE": "PINKY_BRAKE",
    "THUMBS_UP_RIGHT": "THUMBS_UP",
    "THUMBS_UP_BOTH": "THUMBS_UP",
    "THUMBS_DOWN_RIGHT": "THUMBS_DOWN",
}

CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(STATIC_POSE_CLASSES)}
DEFAULT_DATASET_PATH = DATASETS_DIR / "processed" / "pose_dataset_v1.npz"


@dataclass(frozen=True)
class HandSample:
    clip_id: str
    frame_index: int
    class_id: int
    landmarks: np.ndarray  # (21, 3) float32


def _extract_clip_samples(csv_path: Path) -> tuple[str, list[HandSample]] | None:
    rows = load_two_hand_csv(csv_path)
    if not rows:
        return None
    pose_name = CLIP_LABEL_TO_POSE.get(rows[0][1])
    if pose_name is None:
        return None
    class_id = CLASS_TO_ID[pose_name]
    clip_id = f"{csv_path.parent.name}/{csv_path.stem}"

    samples: list[HandSample] = []
    for frame_idx, (msg, row_label) in enumerate(rows):
        row_pose = CLIP_LABEL_TO_POSE.get(row_label, pose_name)
        row_cid = CLASS_TO_ID[row_pose]
        for hand in msg.hands:
            lms = np.asarray(hand.landmarks, dtype=np.float32)
            samples.append(
                HandSample(
                    clip_id=clip_id,
                    frame_index=frame_idx,
                    class_id=row_cid,
                    landmarks=lms,
                )
            )
    return pose_name, samples


def _split_single_clip_temporal(
    samples: list[HandSample],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    purge_frames: int = 5,
) -> tuple[list[HandSample], list[HandSample], list[HandSample]]:
    """Split a single clip into contiguous temporal blocks with purge gaps between splits."""
    frame_ids = sorted({s.frame_index for s in samples})
    n_frames = len(frame_ids)
    if n_frames < 10:
        return samples, [], []

    train_end_idx = int(round(n_frames * train_frac))
    val_end_idx = int(round(n_frames * (train_frac + val_frac)))

    train_cutoff = frame_ids[min(train_end_idx, n_frames - 1)]
    val_start_idx = min(train_end_idx + purge_frames, n_frames - 1)
    val_start = frame_ids[val_start_idx]
    val_cutoff_idx = max(val_start_idx, min(val_end_idx, n_frames - 1))
    val_cutoff = frame_ids[val_cutoff_idx]
    test_start_idx = min(val_cutoff_idx + purge_frames, n_frames - 1)
    test_start = frame_ids[test_start_idx]

    train = [s for s in samples if s.frame_index < train_cutoff]
    val = [s for s in samples if val_start <= s.frame_index < val_cutoff]
    test = [s for s in samples if s.frame_index >= test_start]
    return train, val, test


def _augment_training_sample(
    landmarks: np.ndarray, rng: np.random.Generator
) -> list[np.ndarray]:
    """Return original + mirrored + slightly jittered variants (train split only)."""
    variants = [landmarks, mirror_hand_landmarks(landmarks)]
    # Small Gaussian landmark jitter for robustness to MediaPipe tracking noise
    jitter = rng.normal(0.0, 0.0025, size=landmarks.shape).astype(np.float32)
    variants.append(landmarks + jitter)
    return variants


def build_pose_dataset(
    raw_dir: Path = RAW_RECORDINGS_DIR,
    output_path: Path = DEFAULT_DATASET_PATH,
    seed: int = 42,
    augment_train: bool = True,
) -> dict[str, object]:
    """Build train/val/test NPZ dataset from recorded gesture CSVs."""
    rng = np.random.default_rng(seed)
    csv_files = sorted(raw_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV recordings found in {raw_dir}")

    by_class_clips: dict[str, dict[str, list[HandSample]]] = defaultdict(dict)
    for csv_path in csv_files:
        parsed = _extract_clip_samples(csv_path)
        if parsed is None:
            continue
        pose_name, clip_samples = parsed
        if not clip_samples:
            continue
        clip_id = clip_samples[0].clip_id
        by_class_clips[pose_name][clip_id] = clip_samples

    train_samples: list[HandSample] = []
    val_samples: list[HandSample] = []
    test_samples: list[HandSample] = []
    split_report: dict[str, str] = {}

    for pose_name in STATIC_POSE_CLASSES:
        clips = by_class_clips.get(pose_name, {})
        if not clips:
            raise ValueError(f"Missing recordings for pose class {pose_name!r}")

        clip_items = sorted(clips.items(), key=lambda kv: kv[0])
        if len(clip_items) >= 3:
            # Strict clip-level split when we have 3+ separate clips for the class
            n = len(clip_items)
            n_val = 1
            n_test = 1
            n_train = n - n_val - n_test
            for cid, s_list in clip_items[:n_train]:
                train_samples.extend(s_list)
                split_report[cid] = "train"
            for cid, s_list in clip_items[n_train : n_train + n_val]:
                val_samples.extend(s_list)
                split_report[cid] = "val"
            for cid, s_list in clip_items[n_train + n_val :]:
                test_samples.extend(s_list)
                split_report[cid] = "test"
        else:
            # Contiguous temporal block split with purge gaps within each clip
            for cid, s_list in clip_items:
                tr, va, te = _split_single_clip_temporal(s_list, purge_frames=5)
                train_samples.extend(tr)
                val_samples.extend(va)
                test_samples.extend(te)
                split_report[cid] = f"temporal_block(tr={len(tr)},va={len(va)},te={len(te)})"

    def _to_xy(samples: list[HandSample], augment: bool) -> tuple[np.ndarray, np.ndarray]:
        xs: list[np.ndarray] = []
        ys: list[int] = []
        for s in samples:
            lms_list = _augment_training_sample(s.landmarks, rng) if augment else [s.landmarks]
            for lms in lms_list:
                xs.append(extract_hand_features_from_array(lms))
                ys.append(s.class_id)
        if not xs:
            return np.zeros((0, FEATURE_DIM), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        return np.stack(xs, axis=0).astype(np.float32), np.array(ys, dtype=np.int64)

    X_train, y_train = _to_xy(train_samples, augment=augment_train)
    X_val, y_val = _to_xy(val_samples, augment=False)
    X_test, y_test = _to_xy(test_samples, augment=False)

    # Shuffle train split deterministically
    perm = rng.permutation(len(X_train))
    X_train, y_train = X_train[perm], y_train[perm]

    # Standardization stats computed strictly on train split
    mean = X_train.mean(axis=0).astype(np.float32)
    std = np.maximum(X_train.std(axis=0), 1e-4).astype(np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        mean=mean,
        std=std,
        classes=np.array(STATIC_POSE_CLASSES),
    )

    return {
        "output_path": str(output_path),
        "feature_dim": FEATURE_DIM,
        "train_count": int(len(X_train)),
        "val_count": int(len(X_val)),
        "test_count": int(len(X_test)),
        "train_class_counts": {c: int((y_train == i).sum()) for i, c in enumerate(STATIC_POSE_CLASSES)},
        "val_class_counts": {c: int((y_val == i).sum()) for i, c in enumerate(STATIC_POSE_CLASSES)},
        "test_class_counts": {c: int((y_test == i).sum()) for i, c in enumerate(STATIC_POSE_CLASSES)},
        "split_report": split_report,
    }


def main() -> None:
    report = build_pose_dataset()
    print(f"Saved dataset: {report['output_path']} (feature_dim={report['feature_dim']})")
    print(
        f"Counts: train={report['train_count']} | val={report['val_count']} | test={report['test_count']}"
    )
    print(f"  train per class: {report['train_class_counts']}")
    print(f"  val   per class: {report['val_class_counts']}")
    print(f"  test  per class: {report['test_class_counts']}")
    print("Split assignments:")
    for cid, status in report["split_report"].items():
        print(f"  {cid}: {status}")


if __name__ == "__main__":
    main()
