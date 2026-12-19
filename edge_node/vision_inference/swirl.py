"""Deterministic temporal trajectory recognizer for the dynamic SWIRL gesture."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class SwirlEvent:
    """Discrete event emitted once upon completion of a full circular hand trajectory."""

    gesture: str
    direction: str  # "CW" or "CCW"
    confidence: float
    start_timestamp: float
    end_timestamp: float
    event_id: str


@dataclass(frozen=True)
class SwirlConfig:
    min_duration_s: float = 0.30
    max_window_s: float = 1.80
    max_gap_s: float = 0.25
    min_samples: int = 10
    min_radius_scales: float = 0.45
    max_radial_cv: float = 0.32
    min_inner_radius_ratio: float = 0.45
    min_aspect_ratio: float = 0.55
    min_octants_visited: int = 7
    min_sweep_rad: float = 5.30  # ~304 deg
    min_direction_consistency: float = 0.78
    max_closure_ratio: float = 1.15
    max_single_step_ratio: float = 0.90
    cooldown_s: float = 1.20


class SwirlTrajectoryRecognizer:
    """Detects completed 360-degree circular hand trajectories in palm-scale-normalized space."""

    def __init__(self, config: SwirlConfig | None = None) -> None:
        self.config = config or SwirlConfig()
        self._points: deque[tuple[float, float, float, float]] = deque()
        self._last_handedness: str | None = None
        self._last_seen_t: float | None = None
        self._last_event_t: float = -1e9
        self._event_counter: int = 0

    def reset(self) -> None:
        self._points.clear()
        self._last_handedness = None
        self._last_seen_t = None

    def update(
        self,
        timestamp: float,
        hand_present: bool,
        anchor_x: float = 0.0,
        anchor_y: float = 0.0,
        palm_scale: float = 1.0,
        handedness: str = "Unknown",
    ) -> SwirlEvent | None:
        """Ingest one frame's palm anchor and return a SwirlEvent if a full circle just completed."""
        if not hand_present:
            if self._last_seen_t is not None and (timestamp - self._last_seen_t) > self.config.max_gap_s:
                self.reset()
            return None

        if not (math.isfinite(timestamp) and math.isfinite(anchor_x) and math.isfinite(anchor_y) and math.isfinite(palm_scale)):
            return None
        if palm_scale < 1e-5:
            return None

        if self._last_seen_t is not None and (timestamp - self._last_seen_t) > self.config.max_gap_s:
            self.reset()
        if self._last_handedness is not None and handedness != "Unknown" and self._last_handedness != "Unknown":
            if handedness != self._last_handedness:
                self.reset()

        self._last_seen_t = timestamp
        if handedness != "Unknown":
            self._last_handedness = handedness

        self._points.append((timestamp, anchor_x, anchor_y, palm_scale))
        cutoff = timestamp - self.config.max_window_s
        while self._points and self._points[0][0] < cutoff:
            self._points.popleft()

        if (timestamp - self._last_event_t) < self.config.cooldown_s:
            return None
        if len(self._points) < self.config.min_samples:
            return None

        pts_list = list(self._points)
        n = len(pts_list)
        arr_all = np.asarray(pts_list, dtype=np.float64)
        best_event: SwirlEvent | None = None
        stride = max(1, (n - self.config.min_samples) // 18)

        for start_idx in range(0, n - self.config.min_samples + 1, stride):
            dur = float(arr_all[-1, 0] - arr_all[start_idx, 0])
            if dur < self.config.min_duration_s:
                break
            if dur > self.config.max_window_s:
                continue

            arr = arr_all[start_idx:]
            med_scale = float(np.median(arr[:, 3]))
            if med_scale < 1e-5:
                continue
            xy = arr[:, 1:3] / med_scale
            # Fast O(N) bounding-box reject before covariance/angle math
            span_x = float(np.max(xy[:, 0]) - np.min(xy[:, 0]))
            span_y = float(np.max(xy[:, 1]) - np.min(xy[:, 1]))
            if min(span_x, span_y) < 1.2 * self.config.min_radius_scales:
                continue

            centroid = np.mean(xy, axis=0)
            rel = xy - centroid
            radii = np.linalg.norm(rel, axis=1)
            mean_r = float(np.mean(radii))
            if mean_r < self.config.min_radius_scales:
                continue
            if float(np.min(radii)) < self.config.min_inner_radius_ratio * mean_r:
                continue
            radial_cv = float(np.std(radii)) / max(1e-6, mean_r)
            if radial_cv > self.config.max_radial_cv:
                continue

            # Reject flat ellipses / steering sway via 2D covariance eigenvalue aspect ratio
            cov = np.cov(rel.T)
            eigvals = np.linalg.eigvalsh(cov)
            if eigvals[1] < 1e-8:
                continue
            aspect_ratio = math.sqrt(max(0.0, float(eigvals[0])) / float(eigvals[1]))
            if aspect_ratio < self.config.min_aspect_ratio:
                continue

            # Reject teleport jumps / straight return chords
            steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            if float(np.max(steps)) > self.config.max_single_step_ratio * mean_r:
                continue

            raw_angles = np.arctan2(rel[:, 1], rel[:, 0])
            octants = set(((raw_angles + math.pi) / (math.pi / 4.0)).astype(int).clip(0, 7).tolist())
            if len(octants) < self.config.min_octants_visited:
                continue

            angles = np.unwrap(raw_angles)
            net_sweep = float(angles[-1] - angles[0])
            abs_sweep = abs(net_sweep)
            if abs_sweep < self.config.min_sweep_rad:
                continue

            dtheta = np.diff(angles)
            sign = 1.0 if net_sweep > 0.0 else -1.0
            consistent = float(np.mean((dtheta * sign) > 0.0))
            if consistent < self.config.min_direction_consistency:
                continue

            closure_dist = float(np.linalg.norm(xy[-1] - xy[0]))
            if closure_dist > self.config.max_closure_ratio * mean_r:
                continue

            sweep_score = min(1.0, abs_sweep / (2.0 * math.pi))
            circ_score = max(0.0, 1.0 - radial_cv / self.config.max_radial_cv)
            conf = float(np.clip(0.40 * sweep_score + 0.35 * consistent + 0.25 * circ_score, 0.0, 1.0))
            direction = "CW" if net_sweep > 0.0 else "CCW"

            if best_event is None or conf > best_event.confidence:
                best_event = SwirlEvent(
                    gesture="SWIRL",
                    direction=direction,
                    confidence=round(conf, 4),
                    start_timestamp=float(arr[0, 0]),
                    end_timestamp=float(arr[-1, 0]),
                    event_id="",
                )

        if best_event is not None:
            self._event_counter += 1
            self._last_event_t = timestamp
            self._points.clear()
            return SwirlEvent(
                gesture="SWIRL",
                direction=best_event.direction,
                confidence=best_event.confidence,
                start_timestamp=best_event.start_timestamp,
                end_timestamp=best_event.end_timestamp,
                event_id=f"swirl-{self._event_counter}",
            )
        return None
