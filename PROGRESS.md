# EdgeRacer Rebuild Progress

> Tracks every rebuild step, what is working, what failed or was fixed, and verification results.

## Current Focus
**Phase A (Motion & Smooth Steering AI) + Phase B (Camera / Vision Modality Steps 7.1–7.6):** Motion-to-steering/longitudinal pipeline and synthetic-validated Smartphone 2 / webcam vision pipeline are complete and tested (`55/55` tests passing). Vision deactivation pose updated from `CLOSED_FIST` to right-hand `POINTING_UP` (index finger extended, other fingers curled); the 5-class TFLite model was rebuilt and re-quantized. Next: Step 7.7 (Asphalt Legends live key verification once installed) and live physical camera testing.

---

## Step Log

### Step 0 — Git Archive & Clean Repository Skeleton
- **Status:** Completed
- **What was done:**
  - Archived all prior uncommitted experiments, docs, and models onto branch `archive/pre-rebuild` (`779cc0d`).
  - Created clean branch `rebuild/core-architecture` from `dev`.
  - Established modular PDF-aligned directory structure (`iot_device/`, `camera_device/`, `edge_node/`, `destination/`, `ml/`, `shared/`, `tests/`, `docs/`, `requirements/`).
  - Preserved the 9 real phyphox recordings in `ml/datasets/raw/real/` (git-ignored).
- **Note:** Python package directories use underscores (`iot_device`, `camera_device`, `edge_node`) so standard `python -m ...` and `unittest` imports work cleanly without `sys.path` hacks.

### Step 1 — Shared Protocol & Message Contracts (`shared/`)
- **Status:** Completed & Tested
- **What was done:**
  - Created `shared/config.py`, `shared/messages.py`, `shared/protocol.md`.
  - Implemented strict validation for `MotionSample`, `MotionBatchMessage`, `VisionEventMessage`, and `ControlStateMessage` (rejects NaN/Inf, out-of-range values, negative sequences, invalid gestures).
- **Verification:** `tests/test_shared.py` — 4/4 tests passed.

### Step 2 — Motion Device & Calibration (`iot_device/`)
- **Status:** Completed & Tested
- **What was done:**
  - Built `iot_device/sensor_client/sensor_config.py`, `acquisition.py`, `sender.py`, `recorder.py`, and `iot_device/README.md`.
  - Implemented strict phyphox JSON parsing, asynchronous dual-stream 100 Hz alignment (`StreamAligner`), CSV replay (`replay_csv`), and UDP `MotionBatchMessage` streaming.
  - Inspected all 9 real phyphox clips: confirmed 3D rigid-body gravity rotation (`||accel|| ≈ 9.81 m/s²`) + angular velocity (`gyro`) coupling.
- **Verification:** `tests/test_iot_device.py` — 4/4 tests passed (including loading & aligning all 9 real phyphox clips and UDP loopback replay).

### Step 3 — Smart Physics-Grounded Steering & Longitudinal AI (`ml/`)
- **Status:** Completed & Tested
- **What was done:**
  - Built `edge_node/preprocessing/calibration.py` (`NeutralCalibrator` using Rodrigues 3D gravity alignment to canonical `[1, 0, 0]` + gyro bias removal).
  - Built `ml/data_generation/physics_simulator.py` using true 3D `SO(3)` rigid-body rotation matrices, minimum-jerk smooth steering curves, S-bends, translational push/pull acceleration, hand tremor, and cross-axis wrist coupling.
  - Built `ml/preprocessing/dataset_builder.py` (40 recordings, strict recording-level split 28/6/6, left-right mirror augmentation on train only, train-only normalization).
  - Built `ml/training/train_motion_model.py` (compact temporal-order-preserving 1D CNN, Huber loss, EarlyStopping, ReduceLROnPlateau).
  - Built `ml/evaluation/evaluate_motion.py` and `ml/optimization/quantize_and_benchmark.py` (TFLite Float32 & Dynamic-Range Quantized).
- **Issues Found & Fixed During Testing:**
  - *Issue 1:* Initial `pull_hold` real clip predicted `steer=+0.520` due to slight positive steering bias in deep-pull training recordings. **Fix:** Added exact physical left-right mirror augmentation on the training split and increased accidental cross-axis roll tolerance -> `pull_hold` steering dropped to `+0.061` (`long=-0.965`).
  - *Issue 2:* Initial canonical frame `[9.41, 0.91, -2.21]` baked in a `+5.3°` roll offset. **Fix:** Aligned `NeutralCalibrator` to symmetric `[1, 0, 0]` -> `neutral` clip now predicts `(-0.007, +0.004)`.
  - *Observation:* In `left_push`/`right_push` real clips, the user's wrist relaxed back toward neutral pitch at the end of the 10s hold (`long ≈ 0`), while predicting `+0.57..+0.61` during the active push phase.
- **Metrics & Benchmark:**
  - Held-out test MAE: `steering = 0.0815`, `longitudinal = 0.1099` (RMSE `0.1041` / `0.1598`).
  - `keras_fp32`: `525.27 KB`, `22.94 ms` CPU latency.
  - `tflite_fp32`: `159.02 KB`, `0.0229 ms` CPU latency.
  - `tflite_quant`: **`53.40 KB`**, **`0.0180 ms`** CPU latency, `steering MAE = 0.0819`.
- **Verification:** `tests/test_ml_simulator.py` (2/2) + `tests/test_calibration.py` (2/2) + `tests/test_ml_pipeline.py` (3/3) — all passed.

### Step 4 — Edge Node & Destination Controller (`edge_node/`, `destination/`)
- **Status:** Completed & Tested
- **What was done:**
  - Built `edge_node/`: `receiver/udp_receiver.py`, `motion_inference/predictor.py` (quantized TFLite + One-Euro adaptive filter + smooth deadzone), `control_state/state_manager.py` (`CALIBRATING`/`INACTIVE`/`ACTIVE`/`EMERGENCY_NEUTRAL`), `fusion/fuser.py`, `vision_inference/stub.py`, `monitoring/metrics.py`, and `main.py`.
  - Built `destination/`: `receiver/control_receiver.py` (sequence + stale-timeout watchdog), `game_controller/keyboard_backend.py` (`MockKeyBackend` + `WindowsSendInputBackend`), `game_controller/mapper.py` (simultaneous keys, proportional steering PWM, edge-triggered Nitro, guaranteed key release), and `main.py`.
- **Issues Found & Fixed During Testing:**
  - *Issue 1:* `destination/main.py` had `time.sleep(elapsed - 0.0)` instead of `time.sleep(period - elapsed)`. **Fix:** Corrected sleep calculation.
  - *Issue 2:* End-to-end UDP loopback test initially dropped/reordered packets when blasting 40 batches in <1 ms without pacing, causing `neutral_` to evaluate an early non-settled window (`'W'`). **Fix:** Added 2 ms batch pacing in the test replay loop -> all 5 real-clip end-to-end assertions (`neutral`, `steer_left_hold`, `steer_right_hold`, `left_pull`, `right_pull`) + stale key-release passed.
- **Verification:** `python -m unittest discover -s tests -v` — **19/19 tests passed**.

### Step 5 — End-to-End Replay & Smoothness Verification
- **Status:** Completed & Tested
- **What was done:**
  - Built `ml/evaluation/verify_smoothness.py` to benchmark steering-wheel smoothness, S-bend phase lag, neutral jitter, full-tick pipeline latency, and all 9 real phyphox clips (`ml/evaluation/results/smoothness_report.json` + `smoothness_verification.png`).
  - Built `tests/test_step5_e2e.py` covering session-restart recovery, smoothness/latency regression assertions, and a real 3-process UDP end-to-end replay (`iot_device` -> `edge_node` -> `destination --dry-run`).
  - Added `flush=True` to `edge_node/main.py` and `destination/main.py` telemetry prints for real-time log streaming.
- **Issues Found & Fixed During Testing:**
  - *Issue 1 (Sender Restart Lock-out):* `MotionUdpReceiver` and `ControlUdpReceiver` rejected all packets if a sender restarted and reset `sequence` back to `1`. **Fix:** Added session-restart detection (`sequence <= 5` after `>0.5s` gap or `device_id` change) that resets sequence tracking and clears stale buffered samples.
  - *Issue 2 (Extended Arrow Keys):* `WindowsSendInputBackend` omitted `KEYEVENTF_EXTENDEDKEY` for `LEFT`/`UP`/`RIGHT`/`DOWN`. **Fix:** Added `KEYEVENTF_EXTENDEDKEY` for arrow keys.
  - *Issue 3 (Cold-Start Subprocess Timing):* TensorFlow import in `edge_node` takes ~5s on cold start, causing blind `sleep(2.5)` in E2E tests to miss early packets. **Fix:** Synchronized test startup on `"EdgeNode listening on"` and `"Destination listening on"` stdout readiness lines.
- **Smoothness & Latency Results:**
  - Steering correlation: **`0.9935`** overall, **`0.9920`** on fast S-bend chicane.
  - S-bend phase lag: **`20.0 ms`** (1 control tick at 50 Hz).
  - Neutral hold jitter: **`0.00000`**; second-derivative jerk reduced by **`40.9%`**.
  - Full pipeline tick latency (calibrate + TFLite + One-Euro + state + JSON + mapper): **`0.42 ms` mean**, **`1.02 ms` p95**.
  - Multi-process E2E replay of real `neutral` + `left_pull` clips calibrated cleanly and produced `held=['A', 'S']`.
- **Verification:** `python -m unittest discover -s tests -v` — **22/22 tests passed**.

### Step 6 — Real-Time Steering Wheel Dashboard & Live Phone Readiness
- **Status:** Completed & Tested
- **What was done:**
  - Extended `edge_node/monitoring/metrics.py` with `EdgeTelemetry` JSON serialization and `ResourceMonitor` (OS-native CPU % and RSS RAM MB without external dependencies).
  - Updated `edge_node/main.py` and `shared/config.py` to stream live telemetry snapshots at ~30 Hz to `--monitor-port` (`5558`).
  - Built `edge_node/monitoring/dashboard.py` — a lightweight Tkinter live steering-wheel visualizer (`-135°` to `+135°` smooth wheel rotation, throttle/brake bars, mode badge, inference latency, CPU/RAM, and IMU readout) with stale-stream fallback.
  - Built `iot_device/sensor_client/phyphox_setup.py` to auto-detect the laptop's LAN IPv4 address and update/validate `edgeracer_motion.phyphox`.
  - Updated `iot_device/README.md` with live dashboard and IP-update commands.
- **Issues Found & Fixed During Testing:**
  - *Issue 1 (64-bit Windows `GetProcessMemoryInfo` returning 0.0 MB):* `ctypes.windll.kernel32.GetCurrentProcess()` defaulted to `c_int` return type without explicit `HANDLE` `restype`/`argtypes`. **Fix:** Configured explicit `HANDLE` `restype` and `argtypes` on `K32GetProcessMemoryInfo` -> verified accurate RSS memory reporting (`> 0 MB`).
  - *Issue 2 (LAN IP Drift):* `phyphox_setup` detected the laptop's current LAN IP is `192.168.1.10` while `edgeracer_motion.phyphox` still pointed to `192.168.1.5:1883` (run `python -m iot_device.sensor_client.phyphox_setup --update` before live phone streaming).
- **Verification:** `python -m unittest discover -s tests -v` — **27/27 tests passed**.
- **Live Phone Test (Option B — ~3 min phyphox session):**
  - **Packets:** `4,359` UDP motion batches received from live phone (`192.168.1.4` -> Mosquitto `192.168.1.10:1883` -> `iot_device` -> `edge_node`), **`0` dropped/rejected**.
  - **Control Range Observed:** `steering` in `[-0.992, +0.812]`, `longitudinal` in `[-1.000, +0.976]`.
  - **Simultaneous Controls Verified (`destination --dry-run`):** `['A']`, `['D']`, `['W']`, `['S']`, `['A', 'S']`, `['D', 'S']`, `['A', 'W']`, `['D', 'W']`, plus clean `emergency_neutral` (`[]`) when phyphox stopped.
  - **Edge Performance:** Mean TFLite inference **`0.095 ms`** (max `0.969 ms`), mean CPU **`5.0%`**, steady RAM **`353.3 MB`**.
  - **Note Discovered:** Windows had a background Mosquitto service bound to `127.0.0.1:1883`, so `iot_device.sensor_client.sender` should use `--mqtt-host <LAN_IP>` (or stop the Windows service) when running the local `mosquitto.conf` broker.

### Step 6b — Live Game-Test Steering Precision & Snap-Back Upgrade
- **Status:** Completed & Tested
- **User Feedback Addressed:** First live browser racing game test felt smooth overall, but small turns felt slow/stepped vs. sudden hard turns, and snapping back quickly from a turn lagged.
- **What was changed:**
  - **100 Hz Sigma-Delta Keyboard Steering (`destination/game_controller/mapper.py`, `destination/main.py`):** Replaced the slow 120 ms (`8.3 Hz`) PWM clock with a 100 Hz Sigma-Delta accumulator + precision curve (`|s|^1.25`), removed the double deadzone (`0.02` in mapper), added instant accumulator reset on zero-crossing/direction reversal, and added `--arrows` CLI preset.
  - **Zero-Lag Snap-Back AI & Filter (`ml/data_generation/physics_simulator.py`, `ml/preprocessing/dataset_builder.py`, `edge_node/motion_inference/predictor.py`):** Added fast `0.10–0.25s` `snap_counter` transitions and `±11.5°` accidental-roll tolerance, switched window target to instantaneous `target_tail_samples=1`, retrained & re-quantized `motion_cnn_v2_quant.tflite` (`53.4 KB`, `0.0105 ms` latency), and added `return_boost=2.0` (`d_cutoff=3.0`) to `OneEuroFilter`.
  - **Lower Transport & Loop Latency (`iot_device/sensor_client/edgeracer_motion.phyphox`, `sensor_config.py`, `edge_node/main.py`):** Reduced phyphox batch interval from `0.05s` -> `0.02s` (`batch_samples=2`) and raised `edge_node` default loop rate from `50 Hz` -> `100 Hz`.
- **Measured Improvements:**
  - S-bend phase lag dropped from `20.0 ms` -> **`0.0 ms`** (`steer_corr = 0.9954`, `sbend_corr = 0.9947`, jerk reduction **`46.9%`**).
  - Full pipeline tick latency: **`0.166 ms` mean**, **`0.209 ms` p95**.
  - Fast `0.20s` snap-back (`-0.8 -> 0.0`) reaches `0.000` right at completion and settles cleanly with zero overshoot.
- **Verification:** `python -m unittest discover -s tests -v` — **28/28 tests passed**.

### Step 6c — Micro-Adjustment Precision & 20 ms Pulse Quantum
- **Status:** Completed & Tested
- **User Feedback Addressed:** Second live game test felt snappy, but small steering angles (`< 8°`) felt dead so micro-adjustments were hard to make.
- **Root Cause Diagnosed:**
  - Verified `keras_fp32` vs `tflite_quant` differed by only `0.000–0.004` (quantization was **not** the cause).
  - Simulator `base_roll` (`±3.5°`) + minimum `step_hold` magnitude (`0.15`) taught the CNN to treat `0°–5°` as `0.0`, `predictor.py` applied a `0.08` deadzone, and `mapper.py` emitted `10 ms` single-tick taps that 60 FPS games can miss between frames.
- **What was changed:**
  - **Simulator & Retrained AI (`ml/data_generation/physics_simulator.py`):** Added dedicated `micro_adjust` segments (`0.06–0.25`, `~2.5°–9°`), tightened post-calibration `base_roll` to `±1.0°` and `max_steer_rad` to `24°–40°`, and retrained/re-quantized `motion_cnn_v2_quant.tflite` (`53.4 KB`, `0.0209 ms` latency, longitudinal MAE improved `0.0826 -> 0.0546`).
  - **Predictor (`edge_node/motion_inference/predictor.py`):** Lowered `steer_deadzone` from `0.08` -> `0.04` (keeps `0°–2°` at `0.000` while passing `3°+` micro-adjustments).
  - **Mapper (`destination/game_controller/mapper.py`):** Set `steer_gamma=0.90`, `steer_min_duty=0.10`, `steer_full_lock=0.90`, and added `steer_min_pulse_ticks=2` (`>= 20 ms` pulse quantum at 100 Hz) with instant reset on zero-crossing/reversal.
- **Measured Improvements:**
  - Angle response curve: `0° -> 0.000`, `2° -> 0.000`, `3° -> 12.0% duty`, `5° -> 23.1% duty`, `10° -> 34.3% duty`, `20° -> 76.5% duty`, `40° -> 100%`.
  - `steer_corr = 0.9978`, `sbend_corr = 0.9981`, `sbend_lag_ms = 0.0 ms`, `jerk_reduction_pct = 49.1%`, `pull_hold` steering leakage dropped `0.173 -> 0.024`.
- **Verification:** `python -m unittest discover -s tests -v` — **29/29 tests passed** (including new `test_micro_adjustment_sensitivity_and_neutral_stability` and `>= 20 ms` pulse-width test).

### Step 6d — One-Command Stack Launcher (`run_edgeracer.py`)
- **Status:** Completed & Tested
- **What was done:**
  - Created `run_edgeracer.py` to auto-detect the laptop LAN IP, start Mosquitto if not already listening, launch `destination.main`, `edge_node.main`, `edge_node.monitoring.dashboard`, and `iot_device.sensor_client.sender` in order, wait for `edge_node` TensorFlow cold-start readiness before streaming, and cleanly terminate all processes on `Ctrl+C` or dashboard close.
  - Added `tests/test_launcher.py` (caught and fixed a cold-start race where `--replay` finished before `edge_node` finished loading TensorFlow).
  - Updated `README.md` with one-command quick-start examples.
- **Verification:** `python -m unittest discover -s tests -v` — **31/31 tests passed**.

### Step 6e — 3-Output PD Motion AI (Angle + CNN Velocity Lead & Counter-Steer)
- **Status:** Completed & Tested
- **Goal:** Enable precise lane-keeping and instant counter-steering (rotating back right while still tilted left immediately cancels left steering before crossing `0°`, with zero center drift when held still).
- **What was changed:**
  - **Simulator & Dataset (`ml/data_generation/physics_simulator.py`, `ml/preprocessing/dataset_builder.py`):** Added normalized `steering_velocity` (`d(steer)/dt / 3.0` in `[-1, 1]`) as the 3rd target channel, including exact sign-flipping in left-right mirror augmentation.
  - **3-Output 1D CNN & Quantization (`ml/training/train_motion_model.py`, `ml/optimization/quantize_and_benchmark.py`):** Trained `edgeracer_motion_cnn_v2` with 3 continuous `tanh` outputs `[steering_angle, longitudinal, steering_velocity]` and exported `motion_cnn_v2_quant.tflite` (`53.66 KB`, `0.0106 ms` CPU latency).
  - **PD + Counter-Steer Predictor (`edge_node/motion_inference/predictor.py`):** Added `predict_raw_pd`, C1 soft-deadzone velocity filtering (`vel_deadzone=0.05`), gentle turn-in lead (`vel_lead_gain=0.04`), and smooth counter-steer cancellation (`vel_counter_gain=0.28`, clamped at `0.0` to prevent snap-back overshoot).
- **Issues Found & Fixed During Testing:**
  - *Issue 1:* Initial aggressive gains (`0.25` / `0.65`) with a hard velocity deadzone caused `-120 ms` over-anticipation and `-134%` jerk increase. **Fix:** Switched to C1 soft-deadzone velocity filtering, tuned gains to `0.04` / `0.28`, and clamped counter-steer cancellation at `0.0` -> jerk reduction improved to **`51.7%`** with `steer_corr = 0.9928` and `sbend_corr = 0.9897`.
- **Metrics & Verification:**
  - Held-out test MAE: `steering = 0.0850`, `longitudinal = 0.0514`, `velocity = 0.0319` (`RMSE = 0.0624`).
  - Counter-steer probe (`-0.75 -> -0.30` without crossing `0°`): cancels left steering `> 0.15` ahead of raw angle while rotating right, then settles cleanly back to `-0.25` when held still.
  - Full test suite: `python -m unittest discover -s tests -v` — **32/32 tests passed**.

### Step 6f — Instant-Start, Instant-Cancel Variable Press Duration Mapper
- **Status:** Completed & Tested
- **Goal:** Replace rapid fixed `20 ms` micro-taps with smooth variable press durations per `100 ms` cycle so games with steering ramp-up glide smoothly at small/medium angles and hold solidly at full lock.
- **What was changed:**
  - **`destination/game_controller/mapper.py`:** Implemented instant-start (0 ms wait when leaving neutral), instant-cancel (immediate release on neutral or direction reversal), and linear variable press duration (`20 ms` at `±0.05` -> `60 ms` at `±0.40` -> `90 ms` at `±0.80` -> `100 ms` solid hold at `±0.90+`).
  - **`tests/test_edge_and_destination.py`:** Added assertions for instant start, variable press duration scaling, and mid-press neutral cancellation.
- **Verification:** `python -m unittest discover -s tests -v` — **32/32 tests passed**.

### Step 7 — Camera / Vision Modality (Steps 7.1–7.6, Synthetic-Validated)
- **Status:** Completed & Tested (Steps 7.1–7.6); Step 7.7 (Asphalt Legends live key verification) pending game installation
- **Branch:** `feat/step-7-camera-vision`
- **What was done:**
  - **Proposal Context (`docs/PROPOSAL.md`):** Converted `Smartphone Motion-Controlled Racing Game Proposal.pdf` to Markdown for reference.
  - **Step 7.1 — Dependencies & Camera Client (`requirements/base.txt`, `camera_device/camera_client/`):** Installed `opencv-contrib-python 5.1.0.95`, `mediapipe 1.5.0`, and `websockets 17.4`; built `camera_config.py`, `acquisition.py` (`WebcamLandmarkSource`, `MediaPipeHandExtractor`, `SyntheticLandmarkSource`, 21-point overlay, CSV save/load), `recorder.py`, and `sender.py` (`--source {webcam,phone-web,synthetic}`, `--smoke-test`, `--lan-ip`).
  - **Step 7.2 — Landmark Contracts & Normalization (`shared/`, `edge_node/preprocessing/landmarks.py`):** Updated `VALID_GESTURES` (`NONE`, `OPEN_PALM`, `POINTING_UP`, `THUMBS_UP`, `PEACE_SIGN`, `SWIRL`), added `HandLandmarkFrameMessage` with strict validation, and implemented wrist-relative, palm-scale-invariant, left/right mirror normalization + geometric feature extraction.
  - **Step 7.3 — Synthetic Vision Dataset, Baseline & Quantized MLP (`ml/`):** Built 3D articulated hand-landmark simulator (`ml/data_generation/vision_simulator.py`), session-separated dataset builder (`ml/preprocessing/vision_dataset_builder.py`), compact MLP trainer (`ml/training/train_vision_model.py`, 6,341 params), TFLite Float32 & Dynamic-Range Quantized exporter (`ml/optimization/quantize_vision_and_benchmark.py`), and evaluator (`ml/evaluation/evaluate_vision.py`) comparing `GeometricGestureClassifier` vs `TFLiteGestureClassifier`.
  - **Step 7.4 — Temporal Debouncer & Dynamic `SWIRL` (`edge_node/vision_inference/`, `edge_node/control_state/`, `edge_node/fusion/`):** Built `SwirlTrajectoryRecognizer` (CW/CCW 360° circular trajectory detector rejecting steering sway and partial arcs), `VisionGestureEngine` (4-of-5 debouncing, 2-of-3 priority `POINTING_UP` (index finger raised) deactivation, release-to-`NONE` re-arming, cooldowns), and `--require-vision` fail-safe in `ControllerStateManager` + `fuse_modalities`.
  - **Step 7.5 — Edge Integration & Dashboard (`edge_node/`, `destination/`, `run_edgeracer.py`):** Built `VisionUdpReceiver` (`5557`), extended `EdgeTelemetry` and `SteeringDashboardApp` with live vision status, hand presence, gesture probabilities, `NITRO`/`DRIFT`/`SWIRL` badges, frame age, and pairing URL display; added edge-triggered `drift` in `GameControlMapper` (leaving `SWIRL` unbound until Asphalt Legends bindings are verified); integrated `--vision-source` and `--require-vision` into `edge_node.main` and `run_edgeracer.py`.
  - **Step 7.6 — Smartphone 2 Browser Camera (`camera_device/camera_client/phone_web.py`, `web/index.html`):** Built local HTTP/HTTPS + WebSocket server serving a browser MediaPipe HandLandmarker page (plus Synthetic Test Mode buttons for all 6 gestures) that transmits compact landmark batches over LAN WebSocket to `camera_device` -> UDP `edge_node`.
- **Issues Found & Fixed During Testing:**
  - *Issue 1 (Vision Queue Cleared on Device Switch):* `VisionUdpReceiver.ingest_bytes` cleared `self._queue` on `is_session_restart`, dropping queued `OPEN_PALM` frames when a second `device_id` sent immediately after. **Fix:** Reset `_last_sequence` without clearing already-accepted queued frames.
  - *Issue 2 (Motion Buffer Refill Clobbering Activation):* `ControllerStateManager.step()` reset `mode = CALIBRATING` whenever `has_full_window` was temporarily `False` after a motion sender restart, erasing an `OPEN_PALM` activation that arrived 40 ms earlier. **Fix:** Keep `mode` intact once `is_calibrated=True` and return safe neutral (`reason="buffering_motion"`) until the 100-sample window refills.
  - *Issue 3 (High-FPS Swirl CPU Spike):* At 4x replay speed (120 fps), `SwirlTrajectoryRecognizer` evaluated every start index with `np.cov`/`eigvalsh`. **Fix:** Added O(N) bounding-box pre-filter and bounded start-index stride -> CPU dropped from `115%` to `7–52%` at 4x speed.
- **Vision Metrics & Benchmark (Held-Out Synthetic Sessions):**
  - `GeometricGestureClassifier`: accuracy `0.9542`, macro-F1 `0.9531`, latency `0.3675 ms`, `6.0` false activations/min.
  - `TFLiteGestureClassifier` (`vision_mlp_v1_quant.tflite`): **`10.46 KB`**, accuracy **`1.0000`**, macro-F1 **`1.0000`**, latency **`0.0222 ms`** (`0.0033 ms` raw invoke), **`0.0`** false activations/min.
- **Verification:** `python -m unittest discover -s tests -v` — **55/55 tests passed** (plus `run_edgeracer.py --replay ... --vision-source synthetic --dry-run --no-dashboard` E2E smoke test).
- **Remaining:** Step 7.7 — Verify Asphalt Legends keyboard bindings once installed and test live webcam / Smartphone 2 HTTPS camera capture.
