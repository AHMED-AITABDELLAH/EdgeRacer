
import numpy as np

from config import (
    SAMPLE_RATE,
    ACTIONS,
    MIN_SEGMENT_DURATION,
    MAX_SEGMENT_DURATION,
)


class SensorSimulator:
    """
    Generate synthetic smartphone accelerometer and gyroscope data.

    Each recording contains six channels:
        gyro_x, gyro_y, gyro_z,
        accel_x, accel_y, accel_z
    """

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

        # Simulate small differences in sensor calibration.
        self.gyro_bias = self.rng.normal(0, 0.008, size=3)
        self.accel_bias = self.rng.normal(0, 0.08, size=3)

        # Simulate different movement sensitivities between users.
        self.user_sensitivity = self.rng.uniform(0.8, 1.2)

        # Simulate small hand tremors.
        self.tremor_frequency = self.rng.uniform(5, 10)
        self.tremor_amplitude = self.rng.uniform(0.005, 0.025)

        # Simulate gradual sensor drift.
        self.drift_strength = self.rng.uniform(0.001, 0.008)

    def _generate_action_sequence(self, duration):
        """Create consecutive action segments for one recording."""

        segments = []
        elapsed = 0.0

        while elapsed < duration:
            action = self.rng.choice(ACTIONS)

            segment_duration = self.rng.uniform(
                MIN_SEGMENT_DURATION,
                MAX_SEGMENT_DURATION,
            )

            segment_duration = min(
                segment_duration,
                duration - elapsed,
            )

            segments.append((action, segment_duration))
            elapsed += segment_duration

        return segments

    def _action_targets(self, action):
        """
        Return steering and longitudinal movement targets.

        Steering:
            -1 = left
             0 = neutral
             1 = right

        Longitudinal:
            -1 = brake
             0 = neutral
             1 = accelerate
        """

        if action == "NEUTRAL":
            return 0.0, 0.0

        if action == "STEER_LEFT":
            return -self.rng.uniform(0.4, 1.0), 0.0

        if action == "STEER_RIGHT":
            return self.rng.uniform(0.4, 1.0), 0.0

        if action == "ACCELERATE":
            return 0.0, self.rng.uniform(0.4, 1.0)

        if action == "BRAKE":
            return 0.0, -self.rng.uniform(0.4, 1.0)

        if action == "COMBINED":
            steering = (
                self.rng.choice([-1, 1])
                * self.rng.uniform(0.4, 1.0)
            )

            longitudinal = self.rng.uniform(0.4, 1.0)

            return steering, longitudinal

        raise ValueError(f"Unknown action: {action}")

    def generate_recording(self, duration):
        """
        Generate one continuous sensor recording.

        Returns:
            sensor_data: float32 array of shape (samples, 6)
            labels: action label for each sample
        """

        total_samples = int(duration * SAMPLE_RATE)

        time = np.arange(total_samples) / SAMPLE_RATE

        # Generate the action timeline.
        segments = self._generate_action_sequence(duration)

        steering_target = np.zeros(total_samples)
        longitudinal_target = np.zeros(total_samples)

        # Initialize labels as neutral.
        labels = np.full(
            total_samples,
            "NEUTRAL",
            dtype=object,
        )

        cursor = 0

        for action, segment_duration in segments:
            segment_samples = int(segment_duration * SAMPLE_RATE)

            end = min(
                cursor + segment_samples,
                total_samples,
            )

            steering, longitudinal = self._action_targets(action)

            steering_target[cursor:end] = steering
            longitudinal_target[cursor:end] = longitudinal

            labels[cursor:end] = action

            cursor = end

            if cursor >= total_samples:
                break

        # Smooth movement signals to avoid abrupt physical changes.
        smoothing_samples = int(0.15 * SAMPLE_RATE)

        if smoothing_samples > 1:
            kernel = np.ones(smoothing_samples) / smoothing_samples

            steering_target = np.convolve(
                steering_target,
                kernel,
                mode="same",
            )

            longitudinal_target = np.convolve(
                longitudinal_target,
                kernel,
                mode="same",
            )

        # Apply user-specific sensitivity.
        steering_target *= self.user_sensitivity
        longitudinal_target *= self.user_sensitivity

        # -----------------------------
        # Gyroscope simulation (rad/s)
        # -----------------------------

        gyro_x = self.rng.normal(0, 0.025, total_samples)

        gyro_y = (
            longitudinal_target * 0.35
            + self.rng.normal(0, 0.025, total_samples)
        )

        gyro_z = (
            steering_target * 1.2
            + self.rng.normal(0, 0.035, total_samples)
        )

        # -----------------------------
        # Accelerometer simulation (m/s²)
        # -----------------------------

        accel_x = (
            longitudinal_target * 2.5
            + self.rng.normal(0, 0.12, total_samples)
        )

        accel_y = (
            steering_target * 0.4
            + self.rng.normal(0, 0.12, total_samples)
        )

        accel_z = (
            9.81
            + self.rng.normal(0, 0.10, total_samples)
        )

        # -----------------------------
        # Add hand tremors.
        # -----------------------------

        tremor = (
            self.tremor_amplitude
            * np.sin(
                2 * np.pi * self.tremor_frequency * time
            )
        )

        gyro_x += tremor
        gyro_y += tremor
        gyro_z += tremor

        # -----------------------------
        # Add sensor bias and drift.
        # -----------------------------

        drift = (
            np.linspace(0, self.drift_strength, total_samples)
            * self.rng.choice([-1, 1])
        )

        gyro_x += self.gyro_bias[0] + drift
        gyro_y += self.gyro_bias[1] + drift
        gyro_z += self.gyro_bias[2] + drift

        accel_x += self.accel_bias[0]
        accel_y += self.accel_bias[1]
        accel_z += self.accel_bias[2]

        # Combine all six sensor channels.
        sensor_data = np.column_stack([
            gyro_x,
            gyro_y,
            gyro_z,
            accel_x,
            accel_y,
            accel_z,
        ])

        return sensor_data.astype(np.float32), labels