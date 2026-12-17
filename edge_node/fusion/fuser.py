"""Fuse motion predictions and vision events into a unified ControlStateMessage."""

from __future__ import annotations

from edge_node.control_state.state_manager import ControllerStateManager
from edge_node.vision_inference.stub import VisionState
from shared.messages import ControlStateMessage


def fuse_modalities(
    state_manager: ControllerStateManager,
    timestamp: float,
    motion_age_s: float,
    has_full_window: bool,
    is_calibrated: bool,
    steering: float,
    longitudinal: float,
    vision: VisionState | None = None,
) -> ControlStateMessage:
    nitro = False
    drift = False
    if vision is not None:
        state_manager.on_gesture(vision.gesture, vision.confidence)
        if vision.confidence >= 0.7:
            nitro = vision.gesture == "THUMBS_UP"
            drift = vision.gesture == "DRIFT_POSE"

    return state_manager.step(
        timestamp=timestamp,
        motion_age_s=motion_age_s,
        has_full_window=has_full_window,
        is_calibrated=is_calibrated,
        steering=steering,
        longitudinal=longitudinal,
        nitro=nitro,
        drift=drift,
    )
