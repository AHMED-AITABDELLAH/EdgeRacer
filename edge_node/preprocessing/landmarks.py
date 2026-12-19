"""Hand-landmark validation, normalization, and geometric feature extraction."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from shared.config import LANDMARK_FEATURE_DIM, NUM_HAND_LANDMARKS, VALID_HANDEDNESS

# MediaPipe 21-landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGER_CHAINS: dict[str, tuple[int, int, int, int]] = {
    "thumb": (THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP),
    "index": (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
}


def validate_landmarks(landmarks: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Validate and reshape 21 hand landmarks into a finite ``(21, 3)`` float32 array."""
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.shape == (LANDMARK_FEATURE_DIM,):
        arr = arr.reshape(NUM_HAND_LANDMARKS, 3)
    if arr.shape != (NUM_HAND_LANDMARKS, 3):
        raise ValueError(f"Expected landmarks shape (21, 3) or (63,), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Landmarks contain non-finite (NaN/Inf) values")
    return arr


def compute_palm_scale(pts: np.ndarray) -> float:
    """Compute a finger-curl-invariant palm scale from wrist-to-MCP and palm-width distances."""
    wrist = pts[WRIST]
    mcp_dists = [float(np.linalg.norm(pts[idx] - wrist)) for idx in (INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)]
    palm_width = float(np.linalg.norm(pts[INDEX_MCP] - pts[PINKY_MCP]))
    scale = 0.5 * float(np.mean(mcp_dists)) + 0.5 * palm_width
    if scale < 1e-5:
        raise ValueError(f"Degenerate hand landmarks: palm scale {scale:.2e} is too small")
    return scale


def normalize_landmarks(
    landmarks: np.ndarray | Sequence[Sequence[float]],
    handedness: str = "Right",
    mirror_left: bool = True,
) -> np.ndarray:
    """Normalize 21 landmarks for translation, palm scale, and left/right handedness.

    - Translates wrist (index 0) to ``(0, 0, 0)``.
    - Divides by rigid palm scale so coordinates are invariant to camera distance.
    - Mirrors X for ``handedness == "Left"`` when ``mirror_left=True`` so left and right
      hands share a canonical right-hand coordinate frame.
    """
    if handedness not in VALID_HANDEDNESS:
        raise ValueError(f"handedness must be one of {VALID_HANDEDNESS}, got {handedness!r}")
    pts = validate_landmarks(landmarks).astype(np.float64)
    centered = pts - pts[WRIST : WRIST + 1]
    scale = compute_palm_scale(pts)
    normed = centered / scale
    if mirror_left and handedness == "Left":
        normed[:, 0] *= -1.0
    return normed.astype(np.float32)


def normalize_landmarks_flat(
    landmarks: np.ndarray | Sequence[Sequence[float]],
    handedness: str = "Right",
    mirror_left: bool = True,
) -> np.ndarray:
    """Return flattened ``(63,)`` normalized landmark vector."""
    return normalize_landmarks(landmarks, handedness=handedness, mirror_left=mirror_left).reshape(-1)


def extract_palm_anchor(landmarks: np.ndarray | Sequence[Sequence[float]]) -> tuple[float, float, float]:
    """Return ``(palm_center_x, palm_center_y, palm_scale)`` in raw camera coordinates for trajectory tracking."""
    pts = validate_landmarks(landmarks).astype(np.float64)
    scale = compute_palm_scale(pts)
    center = 0.5 * (pts[WRIST] + pts[MIDDLE_MCP])
    return float(center[0]), float(center[1]), float(scale)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def extract_geometric_features(norm_pts: np.ndarray) -> dict[str, float]:
    """Compute interpretable finger-extension and orientation features from normalized ``(21, 3)`` landmarks."""
    pts = validate_landmarks(norm_pts).astype(np.float64)
    wrist = pts[WRIST]

    features: dict[str, float] = {}
    for name in ("index", "middle", "ring", "pinky"):
        mcp, pip, dip, tip = FINGER_CHAINS[name]
        mcp_dist = max(1e-5, float(np.linalg.norm(pts[mcp] - wrist)))
        tip_dist = float(np.linalg.norm(pts[tip] - wrist))
        pip_dist = float(np.linalg.norm(pts[pip] - wrist))
        # Straightness: alignment between (mcp->pip) and (pip->tip)
        v1 = pts[pip] - pts[mcp]
        v2 = pts[tip] - pts[pip]
        straight = _cosine_similarity(v1, v2)
        # Radial extension relative to palm bone
        ext_ratio = tip_dist / mcp_dist
        tip_over_pip = tip_dist / max(1e-5, pip_dist)
        features[f"{name}_ext_ratio"] = ext_ratio
        features[f"{name}_straight"] = straight
        features[f"{name}_tip_over_pip"] = tip_over_pip

    # Thumb extension & upward orientation (image -Y is upward)
    cmc, tmcp, tip_j, ttip = FINGER_CHAINS["thumb"]
    thumb_vec = pts[ttip] - pts[tmcp]
    thumb_len = float(np.linalg.norm(thumb_vec))
    thumb_straight = _cosine_similarity(pts[tmcp] - pts[cmc], pts[ttip] - pts[tip_j])
    thumb_to_pinky = float(np.linalg.norm(pts[ttip] - pts[PINKY_MCP]))
    thumb_to_index_mcp = float(np.linalg.norm(pts[ttip] - pts[INDEX_MCP]))
    thumb_up_cos = float(-thumb_vec[1] / max(1e-5, thumb_len))

    # Palm uprightness: vector from wrist to middle MCP pointing upward (-Y)
    palm_vec = pts[MIDDLE_MCP] - wrist
    palm_up_cos = float(-palm_vec[1] / max(1e-5, float(np.linalg.norm(palm_vec))))

    features["thumb_len"] = thumb_len
    features["thumb_straight"] = thumb_straight
    features["thumb_to_pinky"] = thumb_to_pinky
    features["thumb_to_index_mcp"] = thumb_to_index_mcp
    features["thumb_up_cos"] = thumb_up_cos
    features["palm_up_cos"] = palm_up_cos
    features["index_middle_spread"] = float(np.linalg.norm(pts[INDEX_TIP] - pts[MIDDLE_TIP]))
    return features
