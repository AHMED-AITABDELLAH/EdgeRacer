# Vision Wheel (`vision_wheel/`) — Isolated Two-Fist Steering & 7-Gesture Control Plan

**Status:** All Steps 1–5 complete and verified (24/24 isolated tests pass). Ready for live Asphalt Legends testing via `python -m vision_wheel.run_vision_wheel --dry-run` (and live without `--dry-run`).  
**Isolation Rule:** All code, models, datasets, tests, and docs for this system live strictly inside `vision_wheel/`. Existing EdgeRacer modules (`iot_device/`, `camera_device/`, `edge_node/`, `destination/`, `ml/`, `shared/`, `tests/`, `run_edgeracer.py`) and the existing 1-hand gesture pipeline remain **untouched and safe**. Existing proven components (such as `motion_cnn_v2_quant.tflite`, `TFLiteMotionPredictor`, `OneEuroFilter`, `MotionSample`, and `WindowsSendInputBackend`) are reused **read-only via imports**.

---

## 1. Confirmed 7-Gesture Vocabulary & Two-Hand Rules

| # | Control / Action | Physical Gesture & Hand Requirement | Behavior | Simultaneous Steering? |
|---|---|---|---|---|
| 1 | **Steering (`STEER`)** | **Both fists** held like a steering wheel and rotated left/right | Continuous `[-1.0, +1.0]` via Virtual IMU -> existing `motion_cnn_v2_quant.tflite` | — |
| 2 | **Accelerate (`INDEX_ACCEL`)** | **BOTH hands** point index finger toward the camera while holding fist grip | Continuous hold (`W` / `UP`) while both hands hold the pose | **Yes** (steer left/right while holding) |
| 3 | **Brake (`PINKY_BRAKE`)** | **BOTH hands** point pinky finger toward the camera while holding fist grip | Continuous hold (`S` / `DOWN`) while both hands hold the pose | **Yes** (steer left/right while holding) |
| 4 | **Controller ON (`ACTIVATE`)** | **RIGHT hand ONLY** `THUMBS_UP` (left hand absent or not `THUMBS_UP`) while `INACTIVE` | Debounced latch -> `ACTIVE` | — |
| 5 | **Controller OFF (`DEACTIVATE`)** | **RIGHT hand** `THUMBS_DOWN` | Priority latch -> `INACTIVE` + immediate release of all keys | — |
| 6 | **Spin / Knock Cars (`CROSS_SPIN`)** | **Both fists** swap/cross into a crossed position | Edge-triggered once per cross (re-arms after uncrossing) -> **double-tap** Brake/Drift key (`S` / `DOWN`) | Resumes steering after uncross |
| 7 | **Nitro (`NITRO`)** | **BOTH hands** `THUMBS_UP` while `ACTIVE` | Edge-triggered once per gesture + cooldown (`SPACE`) | **Yes** |

### Why This 5-Class Per-Hand + Two-Hand Rule Split Is Clean
- The per-hand pose classifier only needs **5 distinct classes**: `FIST`, `INDEX_ACCEL`, `PINKY_BRAKE`, `THUMBS_UP`, `THUMBS_DOWN`.
- **No collision between `ON` and `NITRO`:**
  - `ON` requires `INACTIVE` + **right hand only** `THUMBS_UP` (`left != THUMBS_UP`).
  - `NITRO` requires `ACTIVE` + **both hands** `THUMBS_UP`.
- **No collision between `ACCEL` and `OFF`:**
  - `ACCEL` is **both hands** pointing index toward camera (`INDEX_ACCEL`).
  - `OFF` is **right hand** `THUMBS_DOWN`.
- **No accidental single-hand triggers:** `INDEX_ACCEL`, `PINKY_BRAKE`, and `NITRO` strictly require **both hands** to match the pose.

---

## 2. Key Findings from Step 1 Video Audit (`1 to 6.mp4` & `7 to 8.mp4`)

Running `python -m vision_wheel.capture.video_audit` across both videos showed:
1. **Low framing caused ~75% 1-hand/0-hand dropouts:**
   - `1 to 6.mp4` (33.73 s, 672 frames): 2 hands = `24.4%`, 1 hand = `50.6%`, 0 hands = `25.0%`; median wrist `y = 0.751` (`p90 = 0.846`).
   - `7 to 8.mp4` (11.30 s, 225 frames): 2 hands = `22.2%`, 1 hand = `31.6%`, 0 hands = `46.2%`; median wrist `y = 0.708` (`p90 = 0.847`).
   - **Design impact:** Steering must hold/gently decay across brief `< 0.4 s` dropouts so `gyro_z` never spikes falsely, and live recordings should keep both hands inside the green framing box (`y ≈ 0.30–0.85`).
2. **MediaPipe `Left`/`Right` handedness flips on closed fists:**
   - Left vs. right wheel hand must be tracked by **spatial X position and frame-to-frame continuity**, not MediaPipe's handedness string alone.
3. **3D `z`-depth separates camera-pointing fingers:**
   - `INDEX_ACCEL` shows strong negative `(index_tip.z - index_mcp.z) / palm_scale` (`-0.45` to `-1.00`), `PINKY_BRAKE` shows extended pinky distance + negative `z`, and `THUMBS_DOWN` shows negative `thumb_up_cos` (`-0.89` to `-0.94` observed at `t ≈ 14.8–15.1 s` in `1 to 6.mp4`).
4. **Crossed-fist signature (`CROSS_SPIN`):**
   - Normal wheel wrist separation is `dx ≈ 0.40–0.51`; crossed fists drop to `dx ≈ 0.06–0.16` (`t ≈ 20.68–22.59 s` in `1 to 6.mp4`).

---

## 3. Architecture: Virtual IMU Simulation + Hybrid Edge AI

### Simulating Two-Fist Steering into Virtual Accel & Gyro Events + Full Motion Optimization Chain
The existing `ml/models/motion_cnn_v2_quant.tflite` (`TFLiteMotionPredictor`) expects a `100 Hz` `(100, 6)` window of calibrated `(gyro_x, gyro_y, gyro_z, accel_x, accel_y, accel_z)` matching `ml/data_generation/physics_simulator.py`:
- Neutral canonical gravity: `[9.81, 0.0, 0.0]` (`gyro = [0, 0, 0]`).
- Steering rotation around `+Z`: `theta_steer = -steering * max_steer_rad` (`max_steer_rad ≈ 32° = 0.5585 rad`).
- Exact 3D rigid-body synthesis:
  - `R_wb(t) = R_z(theta_steer(t)) @ R_y(phi_pitch(t))`
  - `accel(t) = R_wb(t)^T @ [9.81, 0.0, 0.0]`
  - `gyro(t) = angular_velocity(R_wb(t-1), R_wb(t))`

After translating the two-fist wheel angle into `(accel, gyro)` values, `vision_wheel` will reuse **all existing EdgeRacer motion optimizations** end-to-end (via `NeutralCalibrator`, `TFLiteMotionPredictor.predict_smooth`, and `GameControlMapper` logic):
1. **Canonical Frame & Standardization:** `100 Hz` `(100, 6)` sliding window aligned to canonical `[1, 0, 0]` (`NeutralCalibrator`) and standardized with `motion_normalization_v2.npz` (`(arr - mean) / std`).
2. **Quantized TFLite 1D CNN (`motion_cnn_v2_quant.tflite`):** Dynamic-range quantized 3-output model (`53.66 KB`, `~0.01–0.02 ms` CPU latency) predicting `[steering_angle, longitudinal, steering_velocity]`.
3. **3-Output PD Velocity Lead & Counter-Steer Cancellation (`TFLiteMotionPredictor.predict_smooth`):**
   - C1 soft-deadzone on `steering_velocity` (`vel_deadzone = 0.05`) to suppress jitter without a hard kink.
   - Gentle turn-in lead (`vel_lead_gain = 0.04`) and smooth counter-steer cancellation (`vel_counter_gain = 0.28`, clamped at `0.0` on zero-crossing to prevent snap-back overshoot).
4. **Adaptive `OneEuroFilter` (`min_cutoff=2.2`, `beta=3.5`, `d_cutoff=3.0`, `return_boost=2.0`):** Smooth at steady holds, zero-lag on fast turns, and `2.0x` return boost when snapping back toward center.
5. **Smooth Rescaled Deadzone (`apply_deadzone`):** `steer_deadzone = 0.04` (and `long_deadzone = 0.12` if Option B is used) rescales smoothly to `[-1, 1]` without a step jump.
6. **100 Hz Instant-Start, Instant-Cancel Variable Press Duration (`GameControlMapper`):** `0 ms` start delay when leaving neutral, `>= 20 ms` minimum pulse quantum (`steer_cycle_s = 0.10`, `steer_min_press_s = 0.020`, `steer_min_duty = 0.15`, `steer_full_lock = 0.92`), solid hold at full lock, and immediate key release on neutral/reversal.

### Model vs. Deterministic Math Breakdown

| Component | Approach | Rationale |
|---|---|---|
| **Hand & 3D Landmark Extraction** | Pretrained `MediaPipe HandLandmarker` (`num_hands=2`) | Extracts 21 3D `(x, y, z)` landmarks per hand in real time. |
| **Two-Fist Wheel Angle (`STEER`)** | Deterministic spatial tracker + dropout hold/decay | Exact `atan2(y_R - y_L, x_R - x_L)` relative to calibrated neutral angle; holds smoothly across `< 0.4 s` dropouts. |
| **Virtual IMU Synthesizer** | Deterministic 3D `SO(3)` physics (`100 Hz`) | Converts smooth wheel angle into `(gyro, accel)` `MotionSample` windows for `motion_cnn_v2_quant.tflite`. |
| **Steering Inference** | Existing `TFLiteMotionPredictor` (`motion_cnn_v2_quant.tflite`) | Reuses the trained 3-output PD 1D CNN + `OneEuroFilter` without retraining. |
| **5-Class Per-Hand Pose Classifier** (`FIST`, `INDEX_ACCEL`, `PINKY_BRAKE`, `THUMBS_UP`, `THUMBS_DOWN`) | **New Compact Quantized TFLite MLP** (`vision_wheel/models/`) | Trained on real 3D `(x, y, z)` + `z`-depth + extension features from your 10-second recordings + video clips. |
| **Two-Hand Rule & Cross-Fist Spin (`CROSS_SPIN`)** | Deterministic spatial/temporal state machine | Enforces both-hand requirement for `INDEX_ACCEL` / `PINKY_BRAKE` / `NITRO`, right-hand-only for `ON` / `OFF`, and wrist-cross detection + uncross re-arming for `CROSS_SPIN`. |

### Virtual IMU Scope (Option A vs. Option B)
- **Option A (Recommended Default):** Two-fist steering -> Virtual IMU (`gyro`, `accel`) -> existing `motion_cnn_v2_quant.tflite`; `INDEX_ACCEL` / `PINKY_BRAKE` -> Pose MLP directly (instant 2–3 frame pedal response, zero pitch cross-talk on steering).
- **Option B (Optional Toggle):** Inject both `theta_steer` and `phi_pitch` (from `INDEX_ACCEL` / `PINKY_BRAKE`) into Virtual IMU -> existing `motion_cnn_v2_quant.tflite`.

---

## 4. Isolated Modular Package Structure (`vision_wheel/`)

```text
vision_wheel/
├── PLAN.md                      # This plan
├── README.md                    # Setup, gesture guide, and CLI commands
├── config.py                    # Isolated gesture labels, thresholds, key bindings, ports
├── messages.py                  # HandObservation, TwoHandFrameMessage, WheelControlState
├── capture/
│   ├── __init__.py
│   ├── two_hand_source.py       # MediaPipe HandLandmarker (num_hands=2) for webcam & video files
│   ├── video_audit.py           # Frame-by-frame inspector & contact-sheet generator for 1 to 6.mp4 / 7 to 8.mp4
│   └── record_gesture.py        # Interactive 10-second webcam gesture recorder with framing guide box
├── ml/
│   ├── __init__.py
│   ├── features.py              # 3D normalized landmarks + z-depth + finger-extension feature vector
│   ├── dataset_builder.py       # Session/clip-separated train/val/test builder + L/R mirroring
│   ├── train_pose_model.py      # Compact 5-class MLP trainer + TFLite float32/quantized export
│   └── evaluate_pose_model.py   # Confusion matrix, per-class F1, latency, false-trigger report
├── models/                      # Isolated 5-class pose TFLite model + normalization stats
├── tracking/
│   ├── __init__.py
│   ├── wheel_tracker.py         # Spatial L/R fist pairing, neutral calibration, dropout hold/decay
│   ├── cross_spin.py            # Crossed-fist detector + uncross re-arming
│   └── virtual_imu.py           # 100 Hz 3D rigid-body Virtual IMU synthesizer (accel + gyro)
├── engine/
│   ├── __init__.py
│   ├── gesture_state.py         # Both-hand / right-hand rules, debouncing, ON/OFF, simultaneous steer+accel/brake
│   └── pipeline.py              # End-to-end orchestrator (capture -> pose MLP + wheel -> virtual IMU -> CNN)
├── output/
│   ├── __init__.py
│   ├── game_mapper.py           # Reuses WindowsSendInputBackend/MockKeyBackend + non-blocking double-tap SPIN macro
│   └── dashboard.py             # Live HUD (2-hand skeleton, wheel, virtual IMU, 7 gestures)
├── run_vision_wheel.py          # Isolated CLI entrypoint (--source webcam|video, --dry-run, --arrows)
└── tests/                       # Isolated unit & video-replay integration tests
```

---

## 5. Step-by-Step Implementation Plan (With Validation Gates)

### Step 1 — Video Audit & 10-Second Gesture Recorder *(Completed)*
- Built `config.py`, `messages.py`, `capture/two_hand_source.py`, `capture/video_audit.py`, `capture/record_gesture.py`, and `tests/test_step1_capture.py`.
- Audited `1 to 6.mp4` and `7 to 8.mp4` (`vision_wheel/datasets/audit/`).
- **Next before Step 2:** Record 10-second clips with `python -m vision_wheel.capture.record_gesture` for:
  1. `STEER` (two fists turning left/center/right)
  2. `FIST` (two fists steady neutral)
  3. `INDEX_ACCEL` (BOTH hands pointing index toward camera while steering)
  4. `PINKY_BRAKE` (BOTH hands pointing pinky toward camera while steering)
  5. `THUMBS_UP_RIGHT` (RIGHT hand ONLY thumbs up -> ON)
  6. `THUMBS_DOWN_RIGHT` (RIGHT hand ONLY thumbs down -> OFF)
  7. `THUMBS_UP_BOTH` (BOTH hands thumbs up -> Nitro)
  8. `CROSS_SPIN` (crossing both fists 3–4 times and uncrossing)

### Step 2 — Two-Hand Capture, Spatial Wheel Tracker & Virtual IMU -> Existing CNN *(Completed)*
- Implemented `tracking/__init__.py`, `tracking/wheel_tracker.py`, `tracking/virtual_imu.py`, `tracking/verify_step2.py`, and `tests/test_step2_tracking_imu.py`.
- Reused the full existing motion optimization chain read-only (`NeutralCalibrator` -> `motion_cnn_v2_quant.tflite` -> single-invoke `TFLiteMotionPredictor` 3-output PD velocity lead/counter-steer, `OneEuroFilter` with `return_boost=2.0`, and `apply_deadzone`).
- Verified across recorded `STEER` and `FIST` CSVs (`python -m vision_wheel.tracking.verify_step2`):
  - `steer_20261225_164702_510745.csv` (164 frames, 65.2% 2-hand): `hold=12`, `decay=28`, `corr=+0.986`, `MAE=0.035` raw / `0.060` smooth, median latency `0.018 ms`.
  - `steer_20261225_171043_733669.csv` (247 frames, 100.0% 2-hand): `hold=0`, `decay=0`, `corr=+0.990`, `MAE=0.113` raw / `0.133` smooth, median latency `0.026 ms`.
  - `fist_20261225_171131_852142.csv` (266 frames, 100.0% 2-hand): `corr=+0.943`, `MAE=0.023` raw / `0.043` smooth, median latency `0.029 ms`.
- All 12 unit tests (`test_step1_capture` + `test_step2_tracking_imu`) pass.

### Step 3 — Real-Data 3D Pose Dataset & Quantized 5-Class TFLite Pose Model *(Completed)*
- Implemented `ml/__init__.py`, `ml/features.py` (77-D: 60 wrist-centered palm-normalized 3D coords + 17 extension/`z`-depth/orientation features), `ml/dataset_builder.py` (clip-level split for `FIST`, purge-gapped temporal block split for 1–2 clip classes, L/R mirroring + jitter augmentation on train only), `ml/train_pose_model.py` (`TFLitePoseClassifier` + float32/quantized export), `ml/evaluate_pose_model.py`, and `tests/test_step3_pose_ml.py`.
- Dataset: `train=7467 | val=510 | test=765` (`vision_wheel/datasets/processed/pose_dataset_v1.npz`).
- Model: `pose_mlp_v1_f32.tflite` (`30.55 KB`, `99.87%` test acc, `0.010 ms` median) and `pose_mlp_v1_quant.tflite` (`11.32 KB`, `99.87%` test acc, `764/765`, `0.010 ms` median, p95 `0.025 ms`).
- Per-class F1 (quantized): `FIST=0.999`, `INDEX_ACCEL=1.000`, `PINKY_BRAKE=1.000`, `THUMBS_UP=0.995`, `THUMBS_DOWN=1.000`.
- All 14 unit tests (`test_step1_capture` + `test_step2_tracking_imu` + `test_step3_pose_ml`) pass.

### Step 4 — Cross-Fist Spin Detector & Two-Hand State Machine *(Completed)*
- Implemented `tracking/cross_spin.py` (`CrossSpinDetector` calibrated from recorded clips: `cross_dx=0.22`, `uncross_dx=0.30`, `confirm=2`, `uncross_confirm=3`, `cooldown=0.80 s`), `engine/__init__.py`, `engine/gesture_state.py` (`TwoHandGestureStateMachine` + `WheelControlState`), `engine/pipeline.py` (`VisionWheelPipeline`), and `tests/test_step4_state.py`.
- Enforces all 7 rules: `INDEX_ACCEL` (both hands), `PINKY_BRAKE` (both hands, overrides accel), `ACTIVATE` (`INACTIVE` + right hand only `THUMBS_UP`), `DEACTIVATE` (right hand `THUMBS_DOWN`, highest priority), `NITRO` (`ACTIVE` + both hands `THUMBS_UP`, edge-triggered + cooldown), `CROSS_SPIN` (crossed fists edge-triggered once per cross with uncross re-arming), and continuous simultaneous steering.
- All 19 unit & real-clip replay tests (`test_step1_capture` + `test_step2_tracking_imu` + `test_step3_pose_ml` + `test_step4_state`) pass in `1.183 s`.

### Step 5 — Output Mapper, Live HUD & Isolated Test Suite *(Completed)*
- Implemented `output/__init__.py`, `output/game_mapper.py` (reuses `GameControlMapper`, `WindowsSendInputBackend`, and `MockKeyBackend` read-only + non-blocking double-tap `S`/`DOWN` macro for `CROSS_SPIN` + non-blocking `SPACE` pulse for `NITRO`), `output/dashboard.py` (`render_dashboard`), `run_vision_wheel.py` (`--source`, `--camera`, `--video`, `--dry-run`, `--arrows`, `--no-display`, `--max-steer-deg`), and `tests/test_step5_output.py`.
- All 24 isolated tests (`vision_wheel/tests/`) pass in `1.138 s`.
- Ready for dry-run and live Asphalt Legends gameplay testing.

---

## 6. Confirmed Decisions

1. **Both-hand requirement:** Confirmed — `INDEX_ACCEL`, `PINKY_BRAKE`, and `NITRO` (`THUMBS_UP_BOTH`) require **both hands** performing the gesture.
2. **ON / OFF gestures:** Confirmed — **Right hand only `THUMBS_UP`** = **ON** (`ACTIVATE`); **Right hand `THUMBS_DOWN`** = **OFF** (`DEACTIVATE`).
3. **Spin / Knock cars:** Confirmed — Crossing both fists (`CROSS_SPIN`) triggers a **double-tap** of the Brake/Drift key (`S` or `DOWN`).
4. **Full Motion Optimization Chain:** Confirmed — After translating two-fist wheel angles into `(accel, gyro)` values, reuse the full existing optimization pipeline (`NeutralCalibrator`, quantized `motion_cnn_v2_quant.tflite`, 3-output PD velocity lead/counter-steer, `OneEuroFilter` with `return_boost=2.0`, `apply_deadzone`, and `GameControlMapper` 100 Hz instant-start/instant-cancel variable press duration).
5. **Virtual IMU Scope (confirm Option A vs. Option B when ready for Step 2):** Defaulting to **Option A** (steering via Virtual IMU -> existing `motion_cnn_v2_quant.tflite` + optimizations, accel/brake direct from Pose MLP).
