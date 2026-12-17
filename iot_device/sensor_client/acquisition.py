"""Phyphox MQTT payload parsing, dual-stream 100 Hz alignment, and CSV loading."""

from __future__ import annotations

import csv
import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from shared.config import SAMPLE_RATE_HZ
from shared.messages import MotionSample


SENSOR_KEYS = {
    "acc": ("accT", "accX", "accY", "accZ"),
    "gyr": ("gyrT", "gyrX", "gyrY", "gyrZ"),
}


def parse_phyphox_payload(
    payload: bytes | str,
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    """Decode one phyphox JSON batch into ``(acc_rows, gyr_rows)``.

    Each row is ``(t, x, y, z)`` with finite floats.
    """
    try:
        data: Any = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON payload: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Payload must be a JSON object")

    parsed: dict[str, list[tuple[float, float, float, float]]] = {"acc": [], "gyr": []}
    for sensor, keys in SENSOR_KEYS.items():
        values = [data.get(key) for key in keys]
        if all(v is None for v in values):
            continue
        if any(not isinstance(v, list) for v in values):
            raise ValueError(f"{sensor} batch must contain arrays {', '.join(keys)}")
        lengths = {len(v) for v in values}
        if len(lengths) != 1:
            raise ValueError(
                f"{sensor} arrays have unequal lengths: {dict(zip(keys, map(len, values)))}"
            )
        for sample in zip(*values):
            try:
                row = tuple(float(c) for c in sample)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{sensor} sample contains a non-numeric value") from exc
            if not all(math.isfinite(v) for v in row):
                raise ValueError(f"{sensor} sample contains a non-finite value")
            parsed[sensor].append(row)  # type: ignore[arg-type]

    if not parsed["acc"] and not parsed["gyr"]:
        raise ValueError("Payload contains no accelerometer or gyroscope samples")
    return parsed["acc"], parsed["gyr"]


def align_streams_to_grid(
    acc_rows: list[tuple[float, float, float, float]],
    gyr_rows: list[tuple[float, float, float, float]],
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    start_time: float | None = None,
) -> list[MotionSample]:
    """Resample asynchronous acc and gyr streams onto a uniform grid.

    Returns ``MotionSample`` objects ordered as ``(gyro_x, gyro_y, gyro_z, accel_x, accel_y, accel_z)``.
    """
    if len(acc_rows) < 2 or len(gyr_rows) < 2:
        return []

    acc_arr = np.asarray(sorted(acc_rows, key=lambda r: r[0]), dtype=np.float64)
    gyr_arr = np.asarray(sorted(gyr_rows, key=lambda r: r[0]), dtype=np.float64)

    # Deduplicate identical timestamps by keeping the last sample at each timestamp.
    _, acc_idx = np.unique(acc_arr[:, 0], return_index=True)
    acc_arr = acc_arr[acc_idx]
    _, gyr_idx = np.unique(gyr_arr[:, 0], return_index=True)
    gyr_arr = gyr_arr[gyr_idx]

    if len(acc_arr) < 2 or len(gyr_arr) < 2:
        return []

    overlap_start = max(float(acc_arr[0, 0]), float(gyr_arr[0, 0]))
    if start_time is not None:
        overlap_start = max(overlap_start, float(start_time))
    overlap_end = min(float(acc_arr[-1, 0]), float(gyr_arr[-1, 0]))

    dt = 1.0 / float(sample_rate_hz)
    if overlap_end - overlap_start < dt:
        return []

    n_steps = int(math.floor((overlap_end - overlap_start) / dt)) + 1
    grid_t = overlap_start + np.arange(n_steps, dtype=np.float64) * dt
    grid_t = grid_t[grid_t <= overlap_end + 1e-9]
    if len(grid_t) == 0:
        return []

    gyr_interp = np.column_stack(
        [np.interp(grid_t, gyr_arr[:, 0], gyr_arr[:, col]) for col in (1, 2, 3)]
    )
    acc_interp = np.column_stack(
        [np.interp(grid_t, acc_arr[:, 0], acc_arr[:, col]) for col in (1, 2, 3)]
    )

    return [
        MotionSample(
            t=float(grid_t[i]),
            gyro_x=float(gyr_interp[i, 0]),
            gyro_y=float(gyr_interp[i, 1]),
            gyro_z=float(gyr_interp[i, 2]),
            accel_x=float(acc_interp[i, 0]),
            accel_y=float(acc_interp[i, 1]),
            accel_z=float(acc_interp[i, 2]),
        )
        for i in range(len(grid_t))
    ]


class StreamAligner:
    """Incremental aligner that emits newly aligned 100 Hz ``MotionSample`` batches."""

    def __init__(self, sample_rate_hz: int = SAMPLE_RATE_HZ, max_buffer_samples: int = 600) -> None:
        self.sample_rate_hz = sample_rate_hz
        self.dt = 1.0 / float(sample_rate_hz)
        self._acc: deque[tuple[float, float, float, float]] = deque(maxlen=max_buffer_samples)
        self._gyr: deque[tuple[float, float, float, float]] = deque(maxlen=max_buffer_samples)
        self._next_grid_t: float | None = None

    def add_phyphox_payload(self, payload: bytes | str) -> list[MotionSample]:
        acc_rows, gyr_rows = parse_phyphox_payload(payload)
        return self.add_samples(acc_rows, gyr_rows)

    def add_samples(
        self,
        acc_rows: list[tuple[float, float, float, float]],
        gyr_rows: list[tuple[float, float, float, float]],
    ) -> list[MotionSample]:
        # Detect experiment restart (timestamps jumped backwards significantly)
        if acc_rows and self._acc and acc_rows[0][0] < self._acc[-1][0] - 1.0:
            self.reset()
        if gyr_rows and self._gyr and gyr_rows[0][0] < self._gyr[-1][0] - 1.0:
            self.reset()

        self._acc.extend(acc_rows)
        self._gyr.extend(gyr_rows)

        samples = align_streams_to_grid(
            list(self._acc),
            list(self._gyr),
            sample_rate_hz=self.sample_rate_hz,
            start_time=self._next_grid_t,
        )
        if samples:
            self._next_grid_t = samples[-1].t + self.dt
        return samples

    def reset(self) -> None:
        self._acc.clear()
        self._gyr.clear()
        self._next_grid_t = None


def load_phyphox_csv(path: str | Path, sample_rate_hz: int = SAMPLE_RATE_HZ) -> list[MotionSample]:
    """Load a recorded phyphox CSV (``sensor,t,x,y,z``) and align to a uniform grid."""
    csv_path = Path(path)
    acc_rows: list[tuple[float, float, float, float]] = []
    gyr_rows: list[tuple[float, float, float, float]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            sensor = row["sensor"].strip()
            item = (float(row["t"]), float(row["x"]), float(row["y"]), float(row["z"]))
            if sensor == "acc":
                acc_rows.append(item)
            elif sensor == "gyr":
                gyr_rows.append(item)
    return align_streams_to_grid(acc_rows, gyr_rows, sample_rate_hz=sample_rate_hz)
