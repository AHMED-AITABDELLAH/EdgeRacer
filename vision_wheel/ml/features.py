"""3D normalized hand landmark + z-depth + finger-extension feature extraction."""

from __future__ import annotations

import numpy as np

from vision_wheel.config import NUM_HAND_LANDMARKS
from vision_wheel.messages import HandObservation

# 20 non-wrist landmarks * 3 (x, y, z) + 17 engineered 3D pose features = 77
FEATURE_DIM: int = 77

_FINGER_TIPS = (4, 8, 12, 16, 20)
_FINGER_MCPS = (2, 5, 9, 13, 17)


def mirror_hand_landmarks(landmarks: np.ndarray | tuple[tuple[float, float, float], ...]) -> np.ndarray:
    """Mirror 21 (x, y, z) hand landmarks horizontally across the wrist X axis."""
    pts = np.asarray(landmarks, dtype=np.float32).copy()
    if pts.shape != (NUM_HAND_LANDMARKS, 3):
        raise ValueError(f"Expected shape ({NUM_HAND_LANDMARKS}, 3), got {pts.shape}")
    wrist_x = pts[0, 0]
    pts[:, 0] = 2.0 * wrist_x - pts[:, 0]
    return pts


def extract_hand_features_from_array(landmarks: np.ndarray) -> np.ndarray:
    """Extract a 77-D float32 feature vector from a (21, 3) landmark array."""
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (NUM_HAND_LANDMARKS, 3):
        raise ValueError(f"Expected shape ({NUM_HAND_LANDMARKS}, 3), got {pts.shape}")

    wrist = pts[0]
    palm_vec = pts[9] - wrist
    palm_scale = float(np.linalg.norm(palm_vec))
    if palm_scale < 1e-4:
        palm_scale = 1e-4

    # 1. Wrist-centered, palm-scale-normalized 3D coordinates (landmarks 1..20 -> 60 dims)
    rel = (pts - wrist) / palm_scale
    coords_60 = rel[1:].reshape(-1)

    # 2. Fingertip-to-wrist distances (5 dims)
    tip_wrist = np.array([float(np.linalg.norm(rel[t])) for t in _FINGER_TIPS], dtype=np.float32)

    # 3. Fingertip-to-MCP distances (5 dims)
    tip_mcp = np.array(
        [float(np.linalg.norm(rel[t] - rel[m])) for t, m in zip(_FINGER_TIPS, _FINGER_MCPS)],
        dtype=np.float32,
    )

    # 4. Relative z-depth toward camera (5 dims): negative = pointing toward camera
    tip_z = np.array(
        [float(rel[t, 2] - rel[m, 2]) for t, m in zip(_FINGER_TIPS, _FINGER_MCPS)],
        dtype=np.float32,
    )

    # 5. Vertical thumb and palm orientation cosines (2 dims)
    thumb_vec = rel[4] - rel[2]
    thumb_len = max(1e-4, float(np.linalg.norm(thumb_vec)))
    # In image coords y increases downward, so -dy / len > 0 means pointing UP
    thumb_up_cos = float(-thumb_vec[1] / thumb_len)
    palm_up_cos = float(-rel[9, 1] / max(1e-4, float(np.linalg.norm(rel[9]))))

    feats = np.concatenate(
        [
            coords_60,
            tip_wrist,
            tip_mcp,
            tip_z,
            np.array([thumb_up_cos, palm_up_cos], dtype=np.float32),
        ]
    ).astype(np.float32)
    return feats


def extract_hand_features(hand: HandObservation) -> np.ndarray:
    """Extract a 77-D float32 feature vector from a HandObservation."""
    return extract_hand_features_from_array(np.asarray(hand.landmarks, dtype=np.float32))
