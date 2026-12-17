"""Edge node main loop: receives IMU batches, calibrates, runs TFLite AI, and sends ControlStateMessage."""

from __future__ import annotations

import argparse
import socket
import time

import numpy as np

from edge_node.control_state.state_manager import ControllerStateManager
from edge_node.fusion.fuser import fuse_modalities
from edge_node.monitoring.metrics import EdgeTelemetry, ResourceMonitor
from edge_node.motion_inference.predictor import TFLiteMotionPredictor
from edge_node.preprocessing.calibration import NeutralCalibrator
from edge_node.receiver.udp_receiver import MotionUdpReceiver
from shared.config import (
    DEFAULT_DEST_HOST,
    DEFAULT_DEST_PORT,
    DEFAULT_EDGE_HOST,
    DEFAULT_EDGE_MOTION_PORT,
    DEFAULT_MONITOR_PORT,
    WINDOW_SAMPLES,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-host", default=DEFAULT_EDGE_HOST)
    parser.add_argument("--listen-port", type=int, default=DEFAULT_EDGE_MOTION_PORT)
    parser.add_argument("--dest-host", default=DEFAULT_DEST_HOST)
    parser.add_argument("--dest-port", type=int, default=DEFAULT_DEST_PORT)
    parser.add_argument("--monitor-host", default=DEFAULT_EDGE_HOST)
    parser.add_argument("--monitor-port", type=int, default=DEFAULT_MONITOR_PORT)
    parser.add_argument("--calibration-samples", type=int, default=150, help="Neutral samples for startup calibration")
    parser.add_argument("--rate-hz", type=float, default=100.0, help="Control loop rate in Hz")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    receiver = MotionUdpReceiver(args.listen_host, args.listen_port)
    predictor = TFLiteMotionPredictor()
    calibrator = NeutralCalibrator()
    state_manager = ControllerStateManager(auto_activate=True)
    res_monitor = ResourceMonitor()
    dest_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dest_addr = (args.dest_host, args.dest_port)
    mon_addr = (args.monitor_host, args.monitor_port)

    receiver.start()
    print(
        f"EdgeNode listening on {args.listen_host}:{receiver.bound_port} "
        f"-> destination {args.dest_host}:{args.dest_port} (monitor {args.monitor_host}:{args.monitor_port})",
        flush=True,
    )

    period = 1.0 / args.rate_hz
    last_print = 0.0
    last_mon = 0.0
    last_res = (0.0, 0.0)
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

            msg = fuse_modalities(
                state_manager=state_manager,
                timestamp=time.time(),
                motion_age_s=age,
                has_full_window=has_window,
                is_calibrated=calibrator.is_calibrated,
                steering=steering,
                longitudinal=longitudinal,
            )
            dest_sock.sendto(msg.to_json().encode("utf-8"), dest_addr)

            if (t_loop - last_mon) >= 0.033:
                if (t_loop - last_print) >= 0.2:
                    last_res = res_monitor.sample()
                stats = receiver.stats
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
        dest_sock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
