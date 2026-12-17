"""Startup neutral calibration using Rodrigues 3D gravity alignment."""

from __future__ import annotations

import numpy as np

# Canonical neutral gravity direction: pure +X upright landscape frame (zero roll, zero pitch)
CANONICAL_GRAVITY_DIR = np.array([1.0, 0.0, 0.0], dtype=np.float64)


def rotation_matrix_between_vectors(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute 3x3 rotation matrix R such that R @ unit(src) == unit(dst)."""
    a = np.asarray(src, dtype=np.float64)
    b = np.asarray(dst, dtype=np.float64)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-6 or norm_b < 1e-6:
        return np.eye(3, dtype=np.float64)
    a = a / norm_a
    b = b / norm_b

    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c > 1.0 - 1e-9:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-9:
        # 180-degree rotation around an orthogonal axis
        ortho = np.array([0.0, 1.0, 0.0]) if abs(a[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis)
        k = np.array(
            [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
            dtype=np.float64,
        )
        return np.eye(3, dtype=np.float64) + 2.0 * (k @ k)

    k = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + k + (k @ k) * (1.0 / (1.0 + c))


class NeutralCalibrator:
    """Aligns incoming 6-axis IMU samples to the canonical neutral grip frame."""

    def __init__(self) -> None:
        self.gyro_bias = np.zeros(3, dtype=np.float32)
        self.rotation = np.eye(3, dtype=np.float32)
        self.is_calibrated = False

    def fit(self, neutral_samples: np.ndarray) -> None:
        """Fit gyro bias and 3D gravity alignment from stationary neutral samples ``(N, 6)``."""
        arr = np.asarray(neutral_samples, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 6 or len(arr) < 5:
            raise ValueError(f"Expected (N>=5, 6) neutral samples, got {arr.shape}")
        self.gyro_bias = np.median(arr[:, 0:3], axis=0).astype(np.float32)
        measured_accel = np.median(arr[:, 3:6], axis=0)
        rot = rotation_matrix_between_vectors(measured_accel, CANONICAL_GRAVITY_DIR)
        self.rotation = rot.astype(np.float32)
        self.is_calibrated = True

    def transform(self, samples: np.ndarray) -> np.ndarray:
        """Apply bias removal and 3D frame alignment to ``(N, 6)`` or ``(6,)`` samples."""
        arr = np.asarray(samples, dtype=np.float32)
        if not self.is_calibrated:
            return arr.copy()
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        gyro = (arr[:, 0:3] - self.gyro_bias) @ self.rotation.T
        accel = arr[:, 3:6] @ self.rotation.T
        out = np.hstack([gyro, accel]).astype(np.float32)
        return out[0] if single else out

    def reset(self) -> None:
        self.gyro_bias = np.zeros(3, dtype=np.float32)
        self.rotation = np.eye(3, dtype=np.float32)
        self.is_calibrated = False
