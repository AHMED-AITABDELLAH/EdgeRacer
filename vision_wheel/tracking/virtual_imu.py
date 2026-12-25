"""100 Hz 3D rigid-body Virtual IMU synthesizer + full EdgeRacer motion optimization chain."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from edge_node.motion_inference.predictor import (
    DEFAULT_NORM_PATH,
    DEFAULT_TFLITE_PATH,
    TFLiteMotionPredictor,
    apply_deadzone,
)
from edge_node.preprocessing.calibration import NeutralCalibrator
from shared.config import SAMPLE_RATE_HZ, WINDOW_SAMPLES
from shared.messages import MotionSample
from vision_wheel.config import DEFAULT_STEER_DEADZONE
from vision_wheel.messages import TwoHandFrameMessage
from vision_wheel.tracking.wheel_tracker import WheelState, WheelTracker

GRAVITY = 9.81
CANONICAL_GRAVITY_VEC = np.array([GRAVITY, 0.0, 0.0], dtype=np.float64)


def _rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _skew_angular_velocity(r_prev: np.ndarray, r_curr: np.ndarray, dt: float) -> np.ndarray:
    """Extract body-frame angular velocity from R_prev^T @ R_curr (matches physics_simulator.py)."""
    if dt <= 0.0:
        return np.zeros(3, dtype=np.float64)
    r_rel = r_prev.T @ r_curr
    return np.array(
        [
            (r_rel[2, 1] - r_rel[1, 2]) / (2.0 * dt),
            (r_rel[0, 2] - r_rel[2, 0]) / (2.0 * dt),
            (r_rel[1, 0] - r_rel[0, 1]) / (2.0 * dt),
        ],
        dtype=np.float64,
    )


class VirtualIMUSynthesizer:
    """Converts two-fist steering angles into calibrated 100 Hz (gyro, accel) windows.

    Matches ``ml/data_generation/physics_simulator.py`` exactly:
    - Neutral canonical gravity: ``[9.81, 0.0, 0.0]``
    - ``theta_steer = -steering * max_steer_rad`` (left < 0 -> +Z rotation -> gyro_z > 0, accel_y < 0)
    - ``R_wb(t) = R_z(theta_steer(t)) @ R_y(phi_pitch(t))``
    - ``accel(t) = R_wb(t)^T @ [9.81, 0.0, 0.0]``
    - ``gyro(t) = angular_velocity(R_wb(t-1), R_wb(t))``
    """

    def __init__(
        self,
        sample_rate_hz: int = SAMPLE_RATE_HZ,
        window_samples: int = WINDOW_SAMPLES,
        max_steer_deg: float = 32.0,
        max_gap_s: float = 0.50,
    ) -> None:
        self.sample_rate_hz = int(sample_rate_hz)
        self.window_samples = int(window_samples)
        self.dt = 1.0 / float(self.sample_rate_hz)
        self.max_steer_rad = math.radians(max_steer_deg)
        self.max_gap_s = max_gap_s

        self._buffer: deque[np.ndarray] = deque(maxlen=self.window_samples)
        self._last_ts: float | None = None
        self._last_steering: float = 0.0
        self._last_pitch_rad: float = 0.0
        self._last_r_wb: np.ndarray = np.eye(3, dtype=np.float64)
        self._time_accum: float = 0.0
        self.reset()

    def reset(self) -> None:
        """Reset sliding window to steady canonical neutral grip."""
        self._buffer.clear()
        neutral_vec = np.array([0.0, 0.0, 0.0, GRAVITY, 0.0, 0.0], dtype=np.float32)
        for _ in range(self.window_samples):
            self._buffer.append(neutral_vec.copy())
        self._last_ts = None
        self._last_steering = 0.0
        self._last_pitch_rad = 0.0
        self._last_r_wb = np.eye(3, dtype=np.float64)
        self._time_accum = 0.0

    def _synthesize_sample(
        self, t: float, steering: float, pitch_rad: float
    ) -> tuple[MotionSample, np.ndarray]:
        theta_steer = -float(np.clip(steering, -1.0, 1.0)) * self.max_steer_rad
        r_wb = _rot_z(theta_steer) @ _rot_y(pitch_rad)
        accel = r_wb.T @ CANONICAL_GRAVITY_VEC
        omega = _skew_angular_velocity(self._last_r_wb, r_wb, self.dt)
        self._last_r_wb = r_wb

        vec = np.array(
            [omega[0], omega[1], omega[2], accel[0], accel[1], accel[2]],
            dtype=np.float32,
        )
        self._buffer.append(vec)
        sample = MotionSample(
            t=float(t),
            gyro_x=float(vec[0]),
            gyro_y=float(vec[1]),
            gyro_z=float(vec[2]),
            accel_x=float(vec[3]),
            accel_y=float(vec[4]),
            accel_z=float(vec[5]),
        )
        return sample, vec

    def step(
        self,
        timestamp: float,
        steering: float,
        pitch_rad: float = 0.0,
    ) -> list[MotionSample]:
        """Advance virtual IMU to ``timestamp`` by linearly interpolating at 100 Hz."""
        target_steer = float(np.clip(steering, -1.0, 1.0))
        target_pitch = float(pitch_rad)

        if self._last_ts is None:
            self._last_ts = timestamp
            self._last_steering = target_steer
            self._last_pitch_rad = target_pitch
            sample, _ = self._synthesize_sample(timestamp, target_steer, target_pitch)
            return [sample]

        dt_total = timestamp - self._last_ts
        if dt_total <= 0.0:
            return []

        if dt_total > self.max_gap_s:
            # Clamp large pauses so angular velocity doesn't spike artificially
            self._last_ts = timestamp - self.dt
            dt_total = self.dt

        self._time_accum += dt_total
        n_steps = int(self._time_accum / self.dt)
        if n_steps <= 0:
            # Not yet a full 10 ms tick; update state target gently
            return []

        start_steer = self._last_steering
        start_pitch = self._last_pitch_rad
        start_ts = self._last_ts
        samples: list[MotionSample] = []

        for i in range(1, n_steps + 1):
            frac = i / float(n_steps)
            s_i = start_steer + (target_steer - start_steer) * frac
            p_i = start_pitch + (target_pitch - start_pitch) * frac
            t_i = start_ts + i * self.dt
            sample, _ = self._synthesize_sample(t_i, s_i, p_i)
            samples.append(sample)

        self._time_accum -= n_steps * self.dt
        self._last_ts = timestamp
        self._last_steering = target_steer
        self._last_pitch_rad = target_pitch
        return samples

    def get_window(self) -> np.ndarray:
        """Return current ``(window_samples, 6)`` float32 IMU window."""
        return np.stack(list(self._buffer), axis=0).astype(np.float32)

    def last_sample(self) -> np.ndarray:
        """Return the most recent ``(6,)`` ``(gyro, accel)`` vector."""
        return self._buffer[-1].copy()


@dataclass(frozen=True)
class SteeringFrameResult:
    """End-to-end Step 2 output for a single TwoHandFrameMessage."""

    wheel: WheelState
    imu_samples_generated: int
    last_imu: np.ndarray  # (6,) calibrated (gx, gy, gz, ax, ay, az)
    raw_cnn_steering: float
    raw_cnn_longitudinal: float
    raw_cnn_velocity: float
    smooth_steering: float
    smooth_longitudinal: float
    cnn_latency_ms: float


class VirtualSteeringPipeline:
    """Full Step 2 chain: WheelTracker -> VirtualIMU -> NeutralCalibrator -> TFLiteMotionPredictor.

    Reuses the exact existing EdgeRacer motion optimization chain read-only:
    - ``NeutralCalibrator`` (canonical ``[1, 0, 0]`` frame)
    - ``motion_cnn_v2_quant.tflite`` (3-output PD 1D CNN)
    - ``TFLiteMotionPredictor.predict_smooth`` (C1 soft-deadzone, PD lead/counter-steer,
      ``OneEuroFilter`` with ``return_boost=2.0``, smooth rescaled ``apply_deadzone``)
    """

    def __init__(
        self,
        max_steer_deg: float = 32.0,
        hold_duration_s: float = 0.40,
        decay_tau_s: float = 0.35,
        steer_deadzone: float = DEFAULT_STEER_DEADZONE,
        model_path: Path = DEFAULT_TFLITE_PATH,
        norm_path: Path = DEFAULT_NORM_PATH,
    ) -> None:
        self.tracker = WheelTracker(
            max_steer_deg=max_steer_deg,
            hold_duration_s=hold_duration_s,
            decay_tau_s=decay_tau_s,
        )
        self.imu = VirtualIMUSynthesizer(max_steer_deg=max_steer_deg)
        self.calibrator = NeutralCalibrator()
        self._fit_canonical_calibrator()
        self.predictor = TFLiteMotionPredictor(
            model_path=model_path,
            norm_path=norm_path,
            steer_deadzone=steer_deadzone,
        )

    def _fit_canonical_calibrator(self) -> None:
        neutral = np.tile(np.array([0.0, 0.0, 0.0, GRAVITY, 0.0, 0.0], dtype=np.float32), (10, 1))
        self.calibrator.fit(neutral)

    def calibrate_neutral(self, angle_rad: float | None = None) -> float:
        """Recalibrate neutral wheel angle and reset IMU/filter histories."""
        new_neutral = self.tracker.calibrate_neutral(angle_rad)
        self.imu.reset()
        self.predictor.reset_filters()
        return new_neutral

    def reset(self) -> None:
        self.tracker.reset()
        self.imu.reset()
        self._fit_canonical_calibrator()
        self.predictor.reset_filters()

    def process_frame(
        self, frame: TwoHandFrameMessage, pitch_rad: float = 0.0
    ) -> SteeringFrameResult:
        """Run one camera frame through tracking, virtual IMU, calibration, and CNN."""
        wheel = self.tracker.update(frame)
        generated = self.imu.step(frame.timestamp, wheel.normalized_steering, pitch_rad=pitch_rad)

        window = self.imu.get_window()
        calibrated_window = self.calibrator.transform(window)
        last_imu = calibrated_window[-1].copy()

        raw_steer, raw_long, raw_vel = self.predictor.predict_raw_pd(calibrated_window)
        latency_ms = self.predictor.last_latency_ms

        # Single-invoke reuse of TFLiteMotionPredictor's exact PD + OneEuroFilter + deadzone chain
        now = frame.timestamp
        smooth_long_pre = self.predictor._long_filter.filter(raw_long, now)
        smooth_vel = self.predictor._vel_filter.filter(raw_vel, now)
        vel_scale = min(1.0, abs(smooth_vel) / max(1e-4, self.predictor.vel_deadzone * 2.0))
        vel_eff = smooth_vel * vel_scale
        self.predictor.last_velocity = vel_eff

        if raw_steer * vel_eff < 0.0:
            blend = min(1.0, abs(vel_eff) / 0.25)
            gain = self.predictor.vel_lead_gain + (
                self.predictor.vel_counter_gain - self.predictor.vel_lead_gain
            ) * blend
            pd_raw = raw_steer + gain * vel_eff
            if pd_raw * raw_steer < 0.0:
                pd_raw = 0.0
        else:
            pd_raw = float(np.clip(raw_steer + self.predictor.vel_lead_gain * vel_eff, -1.0, 1.0))

        smooth_steer_pre = self.predictor._steer_filter.filter(pd_raw, now)
        smooth_steer = apply_deadzone(smooth_steer_pre, self.predictor.steer_deadzone)
        smooth_long = apply_deadzone(smooth_long_pre, self.predictor.long_deadzone)

        return SteeringFrameResult(
            wheel=wheel,
            imu_samples_generated=len(generated),
            last_imu=last_imu,
            raw_cnn_steering=raw_steer,
            raw_cnn_longitudinal=raw_long,
            raw_cnn_velocity=raw_vel,
            smooth_steering=smooth_steer,
            smooth_longitudinal=smooth_long,
            cnn_latency_ms=latency_ms,
        )
