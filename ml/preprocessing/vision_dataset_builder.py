"""Build a leakage-safe, session-separated synthetic dataset for static hand-gesture classification."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from edge_node.preprocessing.landmarks import normalize_landmarks_flat
from ml.data_generation.vision_simulator import generate_static_session
from shared.config import LANDMARK_FEATURE_DIM, PROJECT_ROOT, STATIC_GESTURES

PROCESSED_DIR = PROJECT_ROOT / "ml" / "datasets" / "processed"
DEFAULT_VISION_DATASET = PROCESSED_DIR / "vision_dataset_v1.npz"

NONE_SUBMODES: tuple[str, ...] = (
    "driving_grip",
    "driving_grip",
    "driving_grip",
    "driving_grip",
    "relaxed",
    "relaxed",
    "three_fingers",
    "side_fist",
)


def build_vision_dataset(
    sessions_per_class: int = 60,
    frames_per_session: int = 45,
    train_per_class: int = 40,
    val_per_class: int = 10,
    seed: int = 42,
    output_path: Path = DEFAULT_VISION_DATASET,
) -> Path:
    """Generate synthetic hand-landmark sessions, split strictly by session ID, and save."""
    if train_per_class + val_per_class >= sessions_per_class:
        raise ValueError("train_per_class + val_per_class must leave at least 1 test session per class")

    rng = np.random.default_rng(seed)
    splits: dict[str, dict[str, list[np.ndarray]]] = {
        name: {"x": [], "y": [], "session": []}
        for name in ("train", "val", "test")
    }

    session_counter = 0
    for class_idx, label in enumerate(STATIC_GESTURES):
        class_sessions = []
        for k in range(sessions_per_class):
            sid = session_counter
            session_counter += 1
            handedness = "Right" if (k % 2 == 0) else "Left"
            submode = NONE_SUBMODES[k % len(NONE_SUBMODES)] if label == "NONE" else None
            frames = generate_static_session(
                session_id=sid,
                label=label,
                n_frames=frames_per_session,
                fps=30.0,
                seed=seed * 1000 + sid,
                handedness=handedness,
                none_submode=submode,
            )
            feats = np.stack(
                [normalize_landmarks_flat(m.landmarks, handedness=m.handedness, mirror_left=True) for m, _ in frames],
                axis=0,
            ).astype(np.float32)
            labels = np.full(len(feats), class_idx, dtype=np.int32)
            sids = np.full(len(feats), sid, dtype=np.int32)
            class_sessions.append((feats, labels, sids))

        perm = rng.permutation(sessions_per_class)
        train_idx = set(perm[:train_per_class].tolist())
        val_idx = set(perm[train_per_class : train_per_class + val_per_class].tolist())

        for idx, (feats, labels, sids) in enumerate(class_sessions):
            split_name = "train" if idx in train_idx else "val" if idx in val_idx else "test"
            splits[split_name]["x"].append(feats)
            splits[split_name]["y"].append(labels)
            splits[split_name]["session"].append(sids)

    x_train_raw = np.concatenate(splits["train"]["x"], axis=0)
    y_train = np.concatenate(splits["train"]["y"], axis=0)
    s_train = np.concatenate(splits["train"]["session"], axis=0)

    x_val_raw = np.concatenate(splits["val"]["x"], axis=0)
    y_val = np.concatenate(splits["val"]["y"], axis=0)
    s_val = np.concatenate(splits["val"]["session"], axis=0)

    x_test_raw = np.concatenate(splits["test"]["x"], axis=0)
    y_test = np.concatenate(splits["test"]["y"], axis=0)
    s_test = np.concatenate(splits["test"]["session"], axis=0)

    assert set(s_train.tolist()).isdisjoint(set(s_val.tolist()))
    assert set(s_train.tolist()).isdisjoint(set(s_test.tolist()))
    assert set(s_val.tolist()).isdisjoint(set(s_test.tolist()))

    mean = x_train_raw.mean(axis=0).astype(np.float32)
    std = np.maximum(x_train_raw.std(axis=0), 1e-6).astype(np.float32)

    x_train = ((x_train_raw - mean) / std).astype(np.float32)
    x_val = ((x_val_raw - mean) / std).astype(np.float32)
    x_test = ((x_test_raw - mean) / std).astype(np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        X_train=x_train,
        X_train_raw=x_train_raw,
        y_train=y_train,
        session_train=s_train,
        X_val=x_val,
        X_val_raw=x_val_raw,
        y_val=y_val,
        session_val=s_val,
        X_test=x_test,
        X_test_raw=x_test_raw,
        y_test=y_test,
        session_test=s_test,
        mean=mean,
        std=std,
        classes=np.array(STATIC_GESTURES),
        feature_dim=np.array([LANDMARK_FEATURE_DIM], dtype=np.int32),
    )
    print(
        f"Saved vision dataset to {output_path}: "
        f"train={len(x_train)} ({len(set(s_train.tolist()))} sessions), "
        f"val={len(x_val)} ({len(set(s_val.tolist()))} sessions), "
        f"test={len(x_test)} ({len(set(s_test.tolist()))} sessions)"
    )
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions-per-class", type=int, default=60)
    parser.add_argument("--frames-per-session", type=int, default=45)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_VISION_DATASET)
    args = parser.parse_args()
    build_vision_dataset(
        sessions_per_class=args.sessions_per_class,
        frames_per_session=args.frames_per_session,
        seed=args.seed,
        output_path=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
