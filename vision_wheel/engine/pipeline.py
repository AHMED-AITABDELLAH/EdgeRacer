"""End-to-end VisionWheel orchestrator (capture frame -> steering + pose + spin + state)."""

from __future__ import annotations

from dataclasses import dataclass

from vision_wheel.config import DEFAULT_STEER_DEADZONE
from vision_wheel.engine.gesture_state import TwoHandGestureStateMachine, WheelControlState
from vision_wheel.messages import TwoHandFrameMessage
from vision_wheel.ml.train_pose_model import TFLitePoseClassifier
from vision_wheel.tracking.cross_spin import CrossSpinDetector, CrossSpinStatus
from vision_wheel.tracking.virtual_imu import SteeringFrameResult, VirtualSteeringPipeline


@dataclass(frozen=True)
class PipelineFrameOutput:
    """Complete per-frame output from VisionWheelPipeline."""

    steering: SteeringFrameResult
    left_pose: str | None
    left_conf: float
    right_pose: str | None
    right_conf: float
    cross: CrossSpinStatus
    control: WheelControlState
    pose_latency_ms: float


class VisionWheelPipeline:
    """Connects Step 2 (steering + Virtual IMU CNN), Step 3 (pose MLP), and Step 4 (cross + state)."""

    def __init__(
        self,
        max_steer_deg: float = 32.0,
        hold_duration_s: float = 0.40,
        decay_tau_s: float = 0.35,
        steer_deadzone: float = DEFAULT_STEER_DEADZONE,
        cross_dx_threshold: float = 0.22,
        uncross_dx_threshold: float = 0.30,
        min_pose_confidence: float = 0.65,
    ) -> None:
        self.steering_pipe = VirtualSteeringPipeline(
            max_steer_deg=max_steer_deg,
            hold_duration_s=hold_duration_s,
            decay_tau_s=decay_tau_s,
            steer_deadzone=steer_deadzone,
        )
        self.pose_clf = TFLitePoseClassifier()
        self.cross_detector = CrossSpinDetector(
            cross_dx_threshold=cross_dx_threshold,
            uncross_dx_threshold=uncross_dx_threshold,
        )
        self.state_machine = TwoHandGestureStateMachine(
            min_pose_confidence=min_pose_confidence,
        )

    def calibrate_neutral(self, angle_rad: float | None = None) -> float:
        return self.steering_pipe.calibrate_neutral(angle_rad)

    def reset(self) -> None:
        self.steering_pipe.reset()
        self.cross_detector.reset()
        self.state_machine.reset()

    def process_frame(self, frame: TwoHandFrameMessage) -> PipelineFrameOutput:
        """Process one TwoHandFrameMessage into a validated WheelControlState."""
        steer_res = self.steering_pipe.process_frame(frame)
        wheel = steer_res.wheel

        left_pose: str | None = None
        left_conf = 0.0
        right_pose: str | None = None
        right_conf = 0.0
        pose_lat_ms = 0.0

        if wheel.left_hand is not None:
            left_pose, left_conf, _ = self.pose_clf.predict_hand(wheel.left_hand)
            pose_lat_ms += self.pose_clf.last_latency_ms
        if wheel.right_hand is not None:
            right_pose, right_conf, _ = self.pose_clf.predict_hand(wheel.right_hand)
            pose_lat_ms += self.pose_clf.last_latency_ms

        cross_status = self.cross_detector.update(
            timestamp=frame.timestamp,
            wrist_dx=wheel.wrist_dx,
            num_hands=wheel.num_hands,
        )

        control = self.state_machine.update(
            timestamp=frame.timestamp,
            steering=steer_res.smooth_steering,
            left_pose=left_pose,
            left_conf=left_conf,
            right_pose=right_pose,
            right_conf=right_conf,
            cross_triggered=cross_status.triggered,
        )

        return PipelineFrameOutput(
            steering=steer_res,
            left_pose=left_pose,
            left_conf=left_conf,
            right_pose=right_pose,
            right_conf=right_conf,
            cross=cross_status,
            control=control,
            pose_latency_ms=pose_lat_ms,
        )
