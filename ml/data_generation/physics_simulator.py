"""3D rigid-body IMU simulator calibrated to real phyphox smartphone recordings.

Coordinate convention (phone held horizontally in landscape with both hands):
- +X: top edge of phone (points roughly upward in neutral grip)
- +Y: right edge of phone (points right along long axis)
- +Z: out of screen toward the player

Physical mapping (confirmed from real phyphox recordings):
- Steering left  (target < 0): counter-clockwise wheel rotation around +Z (gyro_z > 0, accel_y < 0)
- Steering right (target > 0): clockwise wheel rotation around +Z (gyro_z < 0, accel_y > 0)
- Pull / Brake   (target < 0): tilt top edge back toward chest around Y (gyro_y < 0, accel_z < 0)
- Push / Accel   (target > 0): tilt/push top edge forward around Y (gyro_y > 0, accel_z > 0)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from shared.config import SAMPLE_RATE_HZ

GRAVITY = 9.81


def _rot_x(angle: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    r = np.zeros((len(angle), 3, 3), dtype=np.float64)
    r[:, 0, 0] = 1.0
    r[:, 1, 1] = c
    r[:, 1, 2] = -s
    r[:, 2, 1] = s
    r[:, 2, 2] = c
    return r


def _rot_y(angle: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    r = np.zeros((len(angle), 3, 3), dtype=np.float64)
    r[:, 0, 0] = c
    r[:, 0, 2] = s
    r[:, 1, 1] = 1.0
    r[:, 2, 0] = -s
    r[:, 2, 2] = c
    return r


def _rot_z(angle: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    r = np.zeros((len(angle), 3, 3), dtype=np.float64)
    r[:, 0, 0] = c
    r[:, 0, 1] = -s
    r[:, 1, 0] = s
    r[:, 1, 1] = c
    r[:, 2, 2] = 1.0
    return r


def _minimum_jerk_blend(u: np.ndarray) -> np.ndarray:
    """Smooth C2 S-curve from 0 to 1 for u in [0, 1]."""
    u = np.clip(u, 0.0, 1.0)
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


def _generate_smooth_axis_trajectory(
    n_samples: int,
    sample_rate_hz: int,
    rng: np.random.Generator,
    include_sweeps: bool = True,
) -> np.ndarray:
    """Generate a smooth continuous target trajectory in [-1, 1] with holds and sweeps."""
    target = np.zeros(n_samples, dtype=np.float64)
    idx = 0
    current_val = 0.0

    # Start with a brief neutral segment so startup windows see neutral
    init_hold = int(rng.uniform(1.0, 2.0) * sample_rate_hz)
    idx = min(init_hold, n_samples)

    while idx < n_samples:
        mode = rng.choice(
            ["step_hold", "micro_adjust", "sweep", "snap_counter", "neutral"],
            p=[
                0.30,
                0.20 if include_sweeps else 0.05,
                0.20 if include_sweeps else 0.0,
                0.18 if include_sweeps else 0.10,
                0.12 if include_sweeps else 0.55,
            ],
        )
        if mode == "neutral":
            next_val = 0.0
            trans_s = rng.uniform(0.15, 0.55)
            hold_s = rng.uniform(1.0, 2.8)
            trans_n = max(5, int(trans_s * sample_rate_hz))
            hold_n = max(10, int(hold_s * sample_rate_hz))
            end_trans = min(idx + trans_n, n_samples)
            u = np.linspace(0.0, 1.0, end_trans - idx, endpoint=True)
            target[idx:end_trans] = current_val + (next_val - current_val) * _minimum_jerk_blend(u)
            idx = end_trans
            end_hold = min(idx + hold_n, n_samples)
            target[idx:end_hold] = next_val
            idx = end_hold
            current_val = next_val
        elif mode == "micro_adjust":
            # Fine lane corrections (2.5 - 9 deg) so the CNN resolves small angles cleanly
            sign = rng.choice([-1.0, 1.0])
            mag = rng.uniform(0.06, 0.25)
            next_val = float(sign * mag)
            trans_s = rng.uniform(0.12, 0.35)
            hold_s = rng.uniform(0.8, 2.2)
            trans_n = max(4, int(trans_s * sample_rate_hz))
            hold_n = max(10, int(hold_s * sample_rate_hz))
            end_trans = min(idx + trans_n, n_samples)
            u = np.linspace(0.0, 1.0, end_trans - idx, endpoint=True)
            target[idx:end_trans] = current_val + (next_val - current_val) * _minimum_jerk_blend(u)
            idx = end_trans
            end_hold = min(idx + hold_n, n_samples)
            target[idx:end_hold] = next_val
            idx = end_hold
            current_val = next_val
        elif mode == "snap_counter":
            # Fast turn-in or snap-back / counter-steer (0.10s - 0.25s) so the CNN tracks rapid corrections
            next_val = 0.0 if abs(current_val) > 0.25 and rng.random() < 0.55 else float(rng.choice([-1.0, 1.0]) * rng.uniform(0.30, 1.0))
            trans_s = rng.uniform(0.10, 0.25)
            hold_s = rng.uniform(0.5, 1.8)
            trans_n = max(4, int(trans_s * sample_rate_hz))
            hold_n = max(8, int(hold_s * sample_rate_hz))
            end_trans = min(idx + trans_n, n_samples)
            u = np.linspace(0.0, 1.0, end_trans - idx, endpoint=True)
            target[idx:end_trans] = current_val + (next_val - current_val) * _minimum_jerk_blend(u)
            idx = end_trans
            end_hold = min(idx + hold_n, n_samples)
            target[idx:end_hold] = next_val
            idx = end_hold
            current_val = next_val
        elif mode == "step_hold":
            sign = rng.choice([-1.0, 1.0])
            mag = rng.uniform(0.15, 1.0)
            next_val = float(sign * mag)
            trans_s = rng.uniform(0.18, 0.65)
            hold_s = rng.uniform(1.0, 3.2)
            trans_n = max(5, int(trans_s * sample_rate_hz))
            hold_n = max(10, int(hold_s * sample_rate_hz))
            end_trans = min(idx + trans_n, n_samples)
            u = np.linspace(0.0, 1.0, end_trans - idx, endpoint=True)
            target[idx:end_trans] = current_val + (next_val - current_val) * _minimum_jerk_blend(u)
            idx = end_trans
            end_hold = min(idx + hold_n, n_samples)
            target[idx:end_hold] = next_val
            idx = end_hold
            current_val = next_val
        else:
            # Smooth sinusoidal S-curve sweep (like winding corners on a track)
            sweep_s = rng.uniform(2.5, 5.0)
            sweep_n = min(max(20, int(sweep_s * sample_rate_hz)), n_samples - idx)
            amp = rng.uniform(0.35, 1.0) * rng.choice([-1.0, 1.0])
            freq = rng.uniform(0.25, 0.65)
            t_seg = np.arange(sweep_n, dtype=np.float64) / sample_rate_hz
            raw_wave = amp * np.sin(2.0 * np.pi * freq * t_seg)
            # Blend smoothly from current_val into the wave over first 0.4s
            blend_n = min(sweep_n, int(0.4 * sample_rate_hz))
            blend = np.ones(sweep_n, dtype=np.float64)
            blend[:blend_n] = _minimum_jerk_blend(np.linspace(0.0, 1.0, blend_n))
            seg = current_val * (1.0 - blend) + raw_wave * blend
            target[idx : idx + sweep_n] = np.clip(seg, -1.0, 1.0)
            current_val = float(target[idx + sweep_n - 1])
            idx += sweep_n

    return np.clip(target, -1.0, 1.0)


def combo_label(steering: np.ndarray, longitudinal: np.ndarray, threshold: float = 0.15) -> np.ndarray:
    """Assign human-readable combination labels for diagnostics and stratification."""
    s_lbl = np.where(steering < -threshold, "LEFT", np.where(steering > threshold, "RIGHT", "NONE"))
    l_lbl = np.where(longitudinal < -threshold, "BRAKE", np.where(longitudinal > threshold, "ACCEL", "NONE"))
    return np.array([f"{s}+{l}" for s, l in zip(s_lbl, l_lbl)], dtype=object)


@dataclass(frozen=True)
class SimulatorParams:
    sample_rate_hz: int = SAMPLE_RATE_HZ
    duration_s: float = 60.0
    # Canonical neutral frame is [9.81, 0, 0] after NeutralCalibrator alignment
    canonical_pitch_rad: float = 0.0
    canonical_roll_rad: float = 0.0


def generate_recording(
    seed: int,
    params: SimulatorParams | None = None,
    calibrated_frame: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate one 60s physics-grounded 6-axis IMU recording.

    Returns:
        sensor_data: float32 array of shape ``(N, 6)`` ordered as
            ``(gyro_x, gyro_y, gyro_z, accel_x, accel_y, accel_z)``.
        targets: float32 array of shape ``(N, 3)`` ordered as
            ``(steering_angle, longitudinal, steering_velocity)`` in ``[-1, 1]``.
        combos: object array of shape ``(N,)`` with combination names.
    """
    cfg = params or SimulatorParams()
    rng = np.random.default_rng(seed)
    n_samples = int(round(cfg.duration_s * cfg.sample_rate_hz))
    dt = 1.0 / float(cfg.sample_rate_hz)

    steering = _generate_smooth_axis_trajectory(n_samples, cfg.sample_rate_hz, rng, include_sweeps=True)
    longitudinal = _generate_smooth_axis_trajectory(n_samples, cfg.sample_rate_hz, rng, include_sweeps=False)

    # Per-session user ergonomics & sensitivity variation (calibrated from real clips)
    max_steer_rad = np.deg2rad(rng.uniform(24.0, 40.0))
    max_pull_rad = np.deg2rad(rng.uniform(35.0, 68.0))
    max_push_rad = np.deg2rad(rng.uniform(8.0, 32.0))

    # Residual grip offset + natural accidental wrist coupling during pure actions
    if calibrated_frame:
        base_pitch = cfg.canonical_pitch_rad + np.deg2rad(rng.uniform(-1.5, 1.5))
        base_roll = cfg.canonical_roll_rad + np.deg2rad(rng.uniform(-1.0, 1.0))
        base_yaw = np.deg2rad(rng.uniform(-2.0, 2.0))
    else:
        base_pitch = cfg.canonical_pitch_rad + np.deg2rad(rng.uniform(-12.0, 12.0))
        base_roll = cfg.canonical_roll_rad + np.deg2rad(rng.uniform(-8.0, 8.0))
        base_yaw = np.deg2rad(rng.uniform(-8.0, 8.0))

    # Natural accidental cross-axis wrist tilt (e.g. slight roll when pulling, slight pitch when steering)
    accidental_roll = np.deg2rad(rng.uniform(-11.5, 11.5)) * np.abs(longitudinal)
    accidental_pitch = np.deg2rad(rng.uniform(-9.0, 9.0)) * np.abs(steering)

    # Steering angle: negative steering (left) -> positive Z rotation (+theta)
    theta_steer = -steering * max_steer_rad + base_roll + accidental_roll
    # Pitch angle: negative longitudinal (pull/brake) -> negative Y rotation (-phi)
    phi_pitch = np.where(
        longitudinal < 0.0,
        longitudinal * max_pull_rad,
        longitudinal * max_push_rad,
    ) + base_pitch + accidental_pitch
    # Small natural hand yaw coupling during steering/pushing
    psi_yaw = base_yaw + 0.08 * theta_steer + rng.normal(0.0, 0.005, size=n_samples)

    # Build 3D rotation matrices R_wb(t) mapping body -> world.
    # Steering rotates around screen normal Z, pitch tilts around body Y.
    r_wb = _rot_z(theta_steer) @ _rot_y(phi_pitch) @ _rot_x(psi_yaw)

    # World gravity points along +X when phone is upright (matching real phyphox neutral [+9.41, +0.90, -2.29])
    # Wait: check sign! With R_y(phi) * [g, 0, 0]^T = [g cos(phi), 0, -g sin(phi)]^T,
    # so R_wb^T * [g, 0, 0]^T gives:
    #   for phi = -13.7 deg: [g cos(-13.7), 0, g sin(-13.7)] = [+9.53, 0, -2.32] -> EXACT MATCH!
    #   for theta = +20 deg (left): R_z(+20)^T * [g, 0, 0] = [g cos(20), -g sin(20), 0] = [+9.22, -3.35, 0] -> EXACT MATCH!
    g_world = np.array([GRAVITY, 0.0, 0.0], dtype=np.float64)
    accel_gravity = np.einsum("nij,j->ni", np.transpose(r_wb, (0, 2, 1)), g_world)

    # Exact body-frame angular velocity from R_wb(t)^T @ R_wb(t+1)
    r_rel = np.transpose(r_wb[:-1], (0, 2, 1)) @ r_wb[1:]
    # Skew-symmetric extraction: omega_x = (R32 - R23)/(2 dt), etc.
    omega = np.zeros((n_samples, 3), dtype=np.float64)
    omega[:-1, 0] = (r_rel[:, 2, 1] - r_rel[:, 1, 2]) / (2.0 * dt)
    omega[:-1, 1] = (r_rel[:, 0, 2] - r_rel[:, 2, 0]) / (2.0 * dt)
    omega[:-1, 2] = (r_rel[:, 1, 0] - r_rel[:, 0, 1]) / (2.0 * dt)
    omega[-1] = omega[-2]

    # Add realistic translational acceleration during push/pull movements (d^2/dt^2 of longitudinal)
    d_long = np.gradient(longitudinal, dt)
    dd_long = np.gradient(d_long, dt)
    accel_linear = np.zeros((n_samples, 3), dtype=np.float64)
    accel_linear[:, 2] = np.clip(0.12 * dd_long, -2.5, 2.5)

    # Hand tremor (4-8 Hz micro-oscillation) + sensor noise + small bias/drift
    t = np.arange(n_samples, dtype=np.float64) * dt
    tremor_freq = rng.uniform(4.5, 7.5)
    tremor_amp_acc = rng.uniform(0.03, 0.12)
    tremor_amp_gyr = rng.uniform(0.01, 0.04)
    tremor = np.sin(2.0 * np.pi * tremor_freq * t + rng.uniform(0, 2 * np.pi))

    gyro_bias = rng.normal(0.0, 0.012, size=3)
    gyro_drift = np.cumsum(rng.normal(0.0, 0.0003, size=(n_samples, 3)), axis=0)
    gyro_noise = rng.normal(0.0, rng.uniform(0.015, 0.045), size=(n_samples, 3))
    gyro = omega + gyro_bias + gyro_drift + gyro_noise + tremor[:, None] * tremor_amp_gyr

    accel_bias = rng.normal(0.0, 0.08, size=3)
    accel_noise = rng.normal(0.0, rng.uniform(0.05, 0.18), size=(n_samples, 3))
    accel = accel_gravity + accel_linear + accel_bias + accel_noise + tremor[:, None] * tremor_amp_acc

    # Normalized steering angular velocity in [-1, 1] (3.0 target-units/s -> full scale)
    steering_velocity = np.clip(np.gradient(steering, dt) / 3.0, -1.0, 1.0)

    sensor_data = np.hstack([gyro, accel]).astype(np.float32)
    targets = np.column_stack([steering, longitudinal, steering_velocity]).astype(np.float32)
    combos = combo_label(steering, longitudinal)
    return sensor_data, targets, combos
