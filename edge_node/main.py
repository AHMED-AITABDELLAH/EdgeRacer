"""Edge node main loop: receives IMU + vision streams, runs TFLite AI, fuses modalities, and sends ControlStateMessage."""

from __future__ import annotations

import argparse
import socket
import time

import numpy as np

from edge_node.control_state.state_manager import ControllerMode, ControllerStateManager
from edge_node.fusion.fuser import fuse_modalities
from edge_node.monitoring.metrics import EdgeTelemetry, ResourceMonitor
from edge_node.motion_inference.predictor import TFLiteMotionPredictor
from edge_node.preprocessing.calibration import NeutralCalibrator
from edge_node.receiver.udp_receiver import MotionUdpReceiver
from edge_node.receiver.vision_receiver import VisionUdpReceiver
from edge_node.vision_inference.gesture_engine import VisionGestureEngine
from edge_node.vision_inference.stub import VisionState
from shared.config import (
    DEFAULT_DEST_HOST,
    DEFAULT_DEST_PORT,
    DEFAULT_EDGE_HOST,
    DEFAULT_EDGE_MOTION_PORT,
    DEFAULT_EDGE_VISION_PORT,
    DEFAULT_MONITOR_PORT,
    STALE_VISION_TIMEOUT_S,
    STATIC_GESTURES,
    WINDOW_SAMPLES,
)
from shared.messages import HandLandmarkFrameMessage, VisionEventMessage


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-host", default=DEFAULT_EDGE_HOST)
    parser.add_argument("--listen-port", type=int, default=DEFAULT_EDGE_MOTION_PORT)
    parser.add_argument("--vision-host", default=DEFAULT_EDGE_HOST)
    parser.add_argument("--vision-port", type=int, default=DEFAULT_EDGE_VISION_PORT)
    parser.add_argument("--dest-host", default=DEFAULT_DEST_HOST)
    parser.add_argument("--dest-port", type=int, default=DEFAULT_DEST_PORT)
    parser.add_argument("--monitor-host", default=DEFAULT_EDGE_HOST)
    parser.add_argument("--monitor-port", type=int, default=DEFAULT_MONITOR_PORT)
    parser.add_argument("--calibration-samples", type=int, default=150, help="Neutral samples for startup calibration")
    parser.add_argument("--rate-hz", type=float, default=100.0, help="Control loop rate in Hz")
    parser.add_argument("--require-vision", action="store_true", help="Require active vision & OPEN_PALM activation")
    parser.add_argument("--vision-stale-timeout", type=float, default=STALE_VISION_TIMEOUT_S)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    receiver = MotionUdpReceiver(args.listen_host, args.listen_port)
    vision_receiver = VisionUdpReceiver(args.vision_host, args.vision_port)
    predictor = TFLiteMotionPredictor()
    vision_engine = VisionGestureEngine()
    calibrator = NeutralCalibrator()
    state_manager = ControllerStateManager(auto_activate=not args.require_vision, require_vision=args.require_vision)
    res_monitor = ResourceMonitor()
    dest_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dest_addr = (args.dest_host, args.dest_port)
    mon_addr = (args.monitor_host, args.monitor_port)

    receiver.start()
    vision_receiver.start()
    print(
        f"EdgeNode listening on {args.listen_host}:{receiver.bound_port} "
        f"(vision {args.vision_host}:{vision_receiver.bound_port}) "
        f"-> destination {args.dest_host}:{args.dest_port} (monitor {args.monitor_host}:{args.monitor_port})",
        flush=True,
    )

    period = 1.0 / args.rate_hz
    last_print = 0.0
    last_mon = 0.0
    last_res = (0.0, 0.0)

    # Persistent vision display state for telemetry/dashboard
    vis_gesture = "NONE"
    vis_conf = 0.0
    vis_hand_present = False
    vis_probs = {g: 0.0 for g in STATIC_GESTURES}
    swirl_count = 0
    last_swirl_dir = ""
    nitro_flash_until = 0.0
    drift_flash_until = 0.0
    swirl_flash_until = 0.0

    try:
        while True:
            t_loop = time.monotonic()
            samples, age = receiver.snapshot(max(WINDOW_SAMPLES, args.calibration_samples))
            has_window = len(samples) >= WINDOW_SAMPLES

            if not calibrator.is_calibrated and len(samples) >= args.calibration_samples and age <= 0.5:
                cal_arr = np.asarray([s.as_vector() for s in samples[-args.calibration_samples :]], dtype=np.float32)
                calibrator.fit(cal_arr)
                state_manager.on_calibration_complete()
                print("Startup neutral calibration complete.", flush=True)

            steering, longitudinal = 0.0, 0.0
            latest_gyro = (0.0, 0.0, 0.0)
            latest_accel = (0.0, 0.0, 0.0)
            if calibrator.is_calibrated and has_window and age <= state_manager.stale_timeout_s:
                win_arr = np.asarray([s.as_vector() for s in samples[-WINDOW_SAMPLES:]], dtype=np.float32)
                cal_win = calibrator.transform(win_arr)
                steering, longitudinal = predictor.predict_smooth(cal_win, timestamp=t_loop)
                latest_gyro = tuple(round(float(v), 3) for v in cal_win[-1, 0:3])
                latest_accel = tuple(round(float(v), 3) for v in cal_win[-1, 3:6])
            elif age > state_manager.stale_timeout_s:
                predictor.reset_filters()

            # Process any newly arrived vision packets in order
            vis_packets = vision_receiver.drain_frames()
            vis_status, vis_age_s, vis_source = vision_receiver.status(args.vision_stale_timeout)
            tick_vision: VisionState | None = None
            act_ev = False
            deact_ev = False
            nitro_ev = False
            drift_ev = False

            effective_active = state_manager.mode == ControllerMode.ACTIVE
            for pkt in vis_packets:
                if isinstance(pkt, HandLandmarkFrameMessage):
                    dec = vision_engine.process_landmark_frame(
                        pkt,
                        controller_active=effective_active,
                        now_monotonic=t_loop,
                    )
                    vis_hand_present = dec.hand_present
                    vis_gesture = dec.debounced_gesture
                    vis_conf = dec.confidence
                    vis_probs = dec.probs
                    if dec.deactivate_event:
                        effective_active = False
                        act_ev = False
                        deact_ev = True
                    elif dec.activate_event:
                        effective_active = True
                        act_ev = True
                        deact_ev = False
                    nitro_ev = nitro_ev or dec.nitro_event
                    drift_ev = drift_ev or dec.drift_event
                    if dec.nitro_event:
                        nitro_flash_until = t_loop + 0.6
                    if dec.drift_event:
                        drift_flash_until = t_loop + 0.6
                    if dec.swirl_event is not None:
                        swirl_count += 1
                        last_swirl_dir = dec.swirl_event.direction
                        swirl_flash_until = t_loop + 0.8
                elif isinstance(pkt, VisionEventMessage):
                    vis_hand_present = pkt.player_present
                    vis_gesture = pkt.gesture
                    vis_conf = pkt.confidence
                    if pkt.gesture == "CLOSED_FIST" and pkt.confidence >= 0.7:
                        effective_active = False
                        act_ev = False
                        deact_ev = True
                    elif pkt.gesture == "OPEN_PALM" and pkt.confidence >= 0.7 and not effective_active:
                        effective_active = True
                        act_ev = True
                        deact_ev = False
                    elif pkt.gesture == "THUMBS_UP" and pkt.confidence >= 0.7 and effective_active:
                        nitro_ev = True
                        nitro_flash_until = t_loop + 0.6
                    elif pkt.gesture == "PEACE_SIGN" and pkt.confidence >= 0.7 and effective_active:
                        drift_ev = True
                        drift_flash_until = t_loop + 0.6
                    elif pkt.gesture == "SWIRL" and pkt.confidence >= 0.7:
                        swirl_count += 1
                        last_swirl_dir = pkt.direction or "CW"
                        swirl_flash_until = t_loop + 0.8

            if vis_packets:
                tick_vision = VisionState(
                    gesture=vis_gesture,
                    confidence=vis_conf,
                    timestamp=time.time(),
                    hand_present=vis_hand_present,
                    vision_status=vis_status,
                    source=vis_source,
                    activate_event=act_ev,
                    deactivate_event=deact_ev,
                    nitro_event=nitro_ev,
                    drift_event=drift_ev,
                    probs=vis_probs,
                    use_edge_events=True,
                )

            if vis_status in ("stale", "disconnected"):
                vis_hand_present = False
                vis_gesture = "NONE"
                vis_conf = 0.0
                vision_engine.reset()

            vision_stale = vis_status in ("stale", "disconnected")
            msg = fuse_modalities(
                state_manager=state_manager,
                timestamp=time.time(),
                motion_age_s=age,
                has_full_window=has_window,
                is_calibrated=calibrator.is_calibrated,
                steering=steering,
                longitudinal=longitudinal,
                vision=tick_vision,
                vision_stale=vision_stale,
            )
            dest_sock.sendto(msg.to_json().encode("utf-8"), dest_addr)

            if (t_loop - last_mon) >= 0.033:
                if (t_loop - last_print) >= 0.2:
                    last_res = res_monitor.sample()
                stats = receiver.stats
                vstats = vision_receiver.stats
                display_gesture = "SWIRL" if t_loop < swirl_flash_until else vis_gesture
                tel = EdgeTelemetry(
                    loop_hz=args.rate_hz,
                    inference_ms=predictor.last_latency_ms,
                    mode=state_manager.mode.value,
                    steering=msg.steering,
                    longitudinal=msg.longitudinal,
                    packets_received=stats["packets_received"],
                    packets_rejected=stats["packets_rejected"],
                    cpu_percent=last_res[0],
                    memory_mb=last_res[1],
                    gyro=latest_gyro,
                    accel=latest_accel,
                    timestamp=msg.timestamp,
                    vision_status=vis_status,
                    vision_source=vis_source,
                    hand_present=vis_hand_present,
                    vision_gesture=display_gesture,
                    vision_confidence=vis_conf,
                    vision_probs=vis_probs,
                    nitro_active=(t_loop < nitro_flash_until),
                    drift_active=(t_loop < drift_flash_until),
                    swirl_count=swirl_count,
                    last_swirl_dir=last_swirl_dir,
                    vision_age_ms=0.0 if vis_age_s == float("inf") else round(vis_age_s * 1000.0, 1),
                    vision_packets_rx=vstats["packets_received"],
                    vision_packets_drop=vstats["packets_rejected"],
                )
                dest_sock.sendto(tel.to_json().encode("utf-8"), mon_addr)
                last_mon = t_loop

                if not args.quiet and (t_loop - last_print) >= 0.2:
                    print(tel.format_line(), flush=True)
                    last_print = t_loop

            elapsed = time.monotonic() - t_loop
            if elapsed < period:
                time.sleep(period - elapsed)
    except KeyboardInterrupt:
        print("Stopping EdgeNode...")
    finally:
        receiver.stop()
        vision_receiver.stop()
        dest_sock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
