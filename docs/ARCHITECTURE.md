# EdgeRacer System Architecture

Aligned with `Smartphone Motion-Controlled Racing Game Proposal.pdf` (Chapters 2, 3, 7):

1. **`iot_device/` (Smartphone 1 — Motion Sensor)**
   - Captures 6-axis IMU (`gyro_x/y/z`, `accel_x/y/z`) via phyphox MQTT or CSV replay.
   - Streams timestamped, sequenced `MotionBatchMessage` packets to `edge_node`.
2. **`camera_device/` (Smartphone 2 — Vision)** *(deferred)*
   - Captures hand gestures (`OPEN_PALM`, `CLOSED_FIST`, `THUMBS_UP`, `DRIFT_POSE`) and sends `VisionEventMessage` to `edge_node`.
3. **`edge_node/` (Laptop A — Edge Processing)**
   - Aligns/resamples IMU streams onto a uniform 100 Hz grid.
   - Performs startup neutral calibration.
   - Runs compact ML inference for smooth continuous steering & longitudinal control.
   - Applies temporal smoothing / deadzone / controller state machine (`Inactive` / `Active` + emergency neutral on stale data).
   - Sends `ControlStateMessage` to `destination`.
4. **`destination/` (Laptop B — Game Host)**
   - Receives `ControlStateMessage` with stale-input watchdog.
   - Maps continuous steering/longitudinal + momentary Nitro/Drift to PC keyboard inputs (`SendInput` on Windows) with guaranteed key release on exit/deactivation/disconnect.
