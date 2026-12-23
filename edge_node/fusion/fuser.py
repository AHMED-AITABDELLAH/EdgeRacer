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
    vision_stale: bool = False,
) -> ControlStateMessage:
    nitro = False
    drift = False
    if vision is not None:
        if vision.use_edge_events:
            if vision.deactivate_event:
                state_manager.on_gesture("POINTING_UP", 1.0)
            elif vision.activate_event:
                state_manager.on_gesture("OPEN_PALM", 1.0)
            nitro = vision.nitro_event
            # Drift deliberately remains unbound until the game key is verified.
            drift = False
        else:
            state_manager.on_gesture(vision.gesture, vision.confidence)
            if vision.confidence >= 0.7:
                nitro = vision.gesture == "THUMBS_UP"
                drift = False

    return state_manager.step(
        timestamp=timestamp,
        motion_age_s=motion_age_s,
        has_full_window=has_full_window,
        is_calibrated=is_calibrated,
        steering=steering,
        longitudinal=longitudinal,
        nitro=nitro,
        drift=drift,
        vision_stale=vision_stale,
    )
