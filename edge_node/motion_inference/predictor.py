"""TFLite motion inference with PD (angle + CNN velocity) & One-Euro smoothing."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from shared.config import PROJECT_ROOT, SENSOR_CHANNELS, WINDOW_SAMPLES

DEFAULT_TFLITE_PATH = PROJECT_ROOT / "ml" / "models" / "motion_cnn_v2_quant.tflite"
DEFAULT_NORM_PATH = PROJECT_ROOT / "ml" / "models" / "motion_normalization_v2.npz"


class OneEuroFilter:
    """Adaptive low-pass filter: smooth at rest, instant on fast turns and snap-backs."""

    def __init__(
        self,
        min_cutoff: float = 2.6,
        beta: float = 4.5,
        d_cutoff: float = 4.0,
        return_boost: float = 2.5,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.return_boost = return_boost
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, x: float, t: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = t
            return x

        dt = max(1e-4, t - self._t_prev)
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        # Boost responsiveness when returning toward center or counter-steering across zero
        returning = (x * self._x_prev < 0.0) or (abs(x) < abs(self._x_prev) - 0.01)
        base_cutoff = self.min_cutoff * (self.return_boost if returning else 1.0)
        cutoff = base_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None


def apply_deadzone(value: float, deadzone: float) -> float:
    """Smoothly rescale outside ``[-deadzone, deadzone]`` to ``[-1, 1]`` without a jump."""
    if abs(value) <= deadzone:
        return 0.0
    sign = 1.0 if value > 0.0 else -1.0
    scaled = (abs(value) - deadzone) / (1.0 - deadzone)
    return float(np.clip(sign * scaled, -1.0, 1.0))


class TFLiteMotionPredictor:
    """Runs quantized TFLite inference on calibrated ``(100, 6)`` windows with PD + One-Euro control.

    Combines the CNN's predicted steering angle with its predicted steering angular velocity:
    - Turning in: velocity lead gives instant lane-keeping response.
    - Holding steady: velocity is zero, so steering equals true phone angle (zero drift).
    - Counter-steering (rotating right while still tilted left): velocity immediately cancels
      or counter-steers before the phone physically crosses 0 deg.
    """

    def __init__(
        self,
        model_path: Path = DEFAULT_TFLITE_PATH,
        norm_path: Path = DEFAULT_NORM_PATH,
        steer_deadzone: float = 0.04,
        long_deadzone: float = 0.12,
        vel_deadzone: float = 0.05,
        vel_lead_gain: float = 0.04,
        vel_counter_gain: float = 0.28,
    ) -> None:
        self.interpreter = tf.lite.Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()
        self._in_idx = self.interpreter.get_input_details()[0]["index"]
        out_details = self.interpreter.get_output_details()[0]
        self._out_idx = out_details["index"]
        self._out_dim = int(out_details["shape"][-1])

        with np.load(norm_path, allow_pickle=False) as data:
            self.mean = data["mean"].astype(np.float32)
            self.std = data["std"].astype(np.float32)
            channels = tuple(data["channels"].astype(str))
        if channels != SENSOR_CHANNELS:
            raise ValueError(f"Channel mismatch: expected {SENSOR_CHANNELS}, got {channels}")

        self.steer_deadzone = steer_deadzone
        self.long_deadzone = long_deadzone
        self.vel_deadzone = vel_deadzone
        self.vel_lead_gain = vel_lead_gain
        self.vel_counter_gain = vel_counter_gain

        self._steer_filter = OneEuroFilter(min_cutoff=2.2, beta=3.5, d_cutoff=3.0, return_boost=2.0)
        self._long_filter = OneEuroFilter(min_cutoff=2.0, beta=2.5, d_cutoff=3.0, return_boost=2.0)
        self._vel_filter = OneEuroFilter(min_cutoff=2.5, beta=3.0, d_cutoff=3.0, return_boost=1.5)
        self.last_latency_ms: float = 0.0
        self.last_velocity: float = 0.0

    def predict_raw_pd(self, calibrated_window: np.ndarray) -> tuple[float, float, float]:
        """Return raw ``(steering_angle, longitudinal, steering_velocity)`` in ``[-1, 1]``."""
        arr = np.asarray(calibrated_window, dtype=np.float32)
        if arr.shape != (WINDOW_SAMPLES, 6):
            raise ValueError(f"Expected shape ({WINDOW_SAMPLES}, 6), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Window contains non-finite values")

        normed = ((arr - self.mean) / self.std)[None, ...]
        t0 = time.perf_counter()
        self.interpreter.set_tensor(self._in_idx, normed)
        self.interpreter.invoke()
        out = self.interpreter.get_tensor(self._out_idx)[0]
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0

        angle = float(np.clip(out[0], -1.0, 1.0))
        longitudinal = float(np.clip(out[1], -1.0, 1.0))
        velocity = float(np.clip(out[2], -1.0, 1.0)) if self._out_dim >= 3 else 0.0
        return angle, longitudinal, velocity

    def predict_raw(self, calibrated_window: np.ndarray) -> tuple[float, float]:
        angle, longitudinal, _ = self.predict_raw_pd(calibrated_window)
        return angle, longitudinal

    def predict_smooth(self, calibrated_window: np.ndarray, timestamp: float | None = None) -> tuple[float, float]:
        raw_angle, raw_long, raw_vel = self.predict_raw_pd(calibrated_window)
        now = time.monotonic() if timestamp is None else timestamp

        smooth_long = self._long_filter.filter(raw_long, now)
        smooth_vel = self._vel_filter.filter(raw_vel, now)
        # Smooth C1 soft-deadzone on velocity (suppresses hand tremor without a hard kink)
        vel_scale = min(1.0, abs(smooth_vel) / max(1e-4, self.vel_deadzone * 2.0))
        vel_eff = smooth_vel * vel_scale
        self.last_velocity = vel_eff

        # Smooth PD steering: gentle lead on turn-in, smooth counter-steer cancellation when rotating back
        if raw_angle * vel_eff < 0.0:
            blend = min(1.0, abs(vel_eff) / 0.25)
            gain = self.vel_lead_gain + (self.vel_counter_gain - self.vel_lead_gain) * blend
            pd_raw = raw_angle + gain * vel_eff
            # Prevent velocity lead from overshooting past 0 during a snap-back to straight
            if pd_raw * raw_angle < 0.0:
                pd_raw = 0.0
        else:
            pd_raw = float(np.clip(raw_angle + self.vel_lead_gain * vel_eff, -1.0, 1.0))
        smooth_steer = self._steer_filter.filter(pd_raw, now)

        return (
            apply_deadzone(smooth_steer, self.steer_deadzone),
            apply_deadzone(smooth_long, self.long_deadzone),
        )

    def reset_filters(self) -> None:
        self._steer_filter.reset()
        self._long_filter.reset()
        self._vel_filter.reset()
        self.last_velocity = 0.0
