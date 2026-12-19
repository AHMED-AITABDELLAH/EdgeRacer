"""Vision state interface shared between vision inference, fusion, and edge telemetry."""

from __future__ import annotations

from dataclasses import dataclass

from edge_node.vision_inference.swirl import SwirlEvent


@dataclass(frozen=True)
class VisionState:
    gesture: str = "NONE"
    confidence: float = 0.0
    player_present: bool = True
    timestamp: float = 0.0
    hand_present: bool = True
    vision_status: str = "waiting"
    source: str = "none"
    activate_event: bool = False
    deactivate_event: bool = False
    nitro_event: bool = False
    drift_event: bool = False
    swirl_event: SwirlEvent | None = None
    probs: dict[str, float] | None = None
    use_edge_events: bool = False
