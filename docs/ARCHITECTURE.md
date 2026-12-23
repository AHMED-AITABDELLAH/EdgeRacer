# EdgeRacer System Architecture

Aligned with `Smartphone Motion-Controlled Racing Game Proposal.pdf` (Chapters 2, 3, 7):

1. **`iot_device/` (Smartphone 1 — Motion Sensor)**
   - Captures 6-axis IMU (`gyro_x/y/z`, `accel_x/y/z`) via phyphox MQTT or CSV replay.
   - Streams timestamped, sequenced `MotionBatchMessage` packets to `edge_node`.
2. **`camera_device/` (Smartphone 2 — Vision)**
   - Supports laptop webcam (`--source webcam`), Smartphone 2 browser camera over LAN WebSocket (`--source phone-web`), and synthetic/CSV landmark replay (`--source synthetic`).
   - Streams timestamped, sequenced `HandLandmarkFrameMessage` (21 hand landmarks) or `VisionEventMessage` (`NONE`, `OPEN_PALM`, `POINTING_UP`, `THUMBS_UP`, `PEACE_SIGN`, `SWIRL`) to `edge_node`.
3. **`edge_node/` (Laptop A — Edge Processing)**
   - Aligns/resamples IMU streams onto a uniform 100 Hz grid and performs startup neutral calibration.
   - Runs compact TFLite ML inference for smooth continuous steering & longitudinal control.
   - Normalizes 21-point hand landmarks, runs quantized TFLite static gesture classification + temporal debouncing + deterministic `SWIRL` trajectory recognition.
   - Applies controller state machine (`CALIBRATING` / `INACTIVE` / `ACTIVE` / `EMERGENCY_NEUTRAL` with optional `--require-vision` fail-safe) and streams live telemetry to the dashboard.
   - Sends `ControlStateMessage` to `destination`.
4. **`destination/` (Laptop B — Game Host)**
   - Receives `ControlStateMessage` with stale-input watchdog.
   - Maps continuous steering/longitudinal + momentary Nitro/Drift to PC keyboard inputs (`SendInput` on Windows) with guaranteed key release on exit/deactivation/disconnect.
