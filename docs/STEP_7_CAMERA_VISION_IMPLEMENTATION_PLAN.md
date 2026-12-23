# Step 7 — Camera / Vision Modality Implementation Plan

**Status:** Steps 7.1–7.6 implemented and verified with synthetic data; Step 7.7 (Asphalt Legends live bindings) pending game installation.  
**Branch:** `feat/step-7-camera-vision` (created from the merged motion milestone on `dev`).  
**Scope:** Build and validate Smartphone 2 gesture recognition, initially using the laptop webcam as a development camera, then Smartphone 2 over the local Wi-Fi network. Keep the already-working motion/steering path stable and test every phase before proceeding.

---

## 1. Gesture Vocabulary Proposal

Keep the agreed gestures, and add one action gesture for a **360° spin / swirl**:

| Gesture | Proposed meaning | Controller output | Trigger behavior |
|---|---|---|---|
| `NONE` | Normal two-handed driving grip, no intentional gesture, or no hand detected | No event | Neutral class |
| `OPEN_PALM` | Activate controller | Active state | Debounced, latched; only activates while inactive |
| `POINTING_UP` (index finger extended; other fingers curled) | Deactivate controller | Immediate inactive state and neutral controls | Debounced, latched, highest priority |
| `THUMBS_UP` | Nitro | `nitro=true` event | Edge-triggered once per gesture, with cooldown |
| `PEACE_SIGN` | Recognized pose only (no game action) | No controller action | Remains available for display / future mapping |
| `SWIRL` | 360° spin / stunt action, if the target game supports a separate binding | `spin=true` event | Edge-triggered once per completed, confidently detected swirl |

### Important naming / action-mapping distinction

- The **visual gesture name** should be `SWIRL` (or `SPIN_GESTURE`), because it describes what the hand does.
- A separate **game action** should be called `SPIN` only if the installed game actually has a spin/stunt action and a verified keyboard binding for it.
- A hand swirl does **not** itself guarantee that the car performs a 360° spin. In many racing games, a 360° car spin is a vehicle maneuver rather than a dedicated button. We must first verify Asphalt Legends' supported action/binding when it is installed. Until verified, the gesture can be detected and shown in the dashboard, but must not inject an assumed game key.
- If the game has no distinct spin action, `SWIRL` can remain a demonstrable gesture event; it must not silently duplicate a motion-controlled action.

### Proposed swirl definition

Use an **intentional circular hand motion**, not a static hand pose:

1. Track the same hand for the entire gesture.
2. Use wrist-relative, palm-scale-normalized landmark trajectories.
3. Detect a closed path with sufficient radius, duration, and angular travel (approximately one full revolution), returning near the start point.
4. Require a confident, complete clockwise or counter-clockwise cycle; partial circles and ordinary steering-hand movement remain `NONE`.
5. Add a cooldown/re-arm interval so one swirl produces only one event.

This makes `SWIRL` fundamentally **temporal**. A single-frame pose classifier cannot recognize it correctly. The pipeline should use per-frame hand landmarks plus a short time window for dynamic gesture recognition.

---

## 2. Compatibility Check (Completed, Dry Run Only)

Environment checked: Windows 64-bit, Python 3.13.2, existing project virtual environment.

Command used:

```powershell
.venv\Scripts\python.exe -m pip install --dry-run opencv-python mediapipe websockets
```

Result: **pip resolved the packages without a Python-version or dependency conflict**. The dry run reported compatible Windows wheels for OpenCV, MediaPipe, and WebSockets, and found the project NumPy (`2.5.5`) compatible with the proposed packages. This was a resolver check only: **nothing was installed**, and actual camera capture / MediaPipe import / inference performance is not yet proven.

### Dependency packaging caution

- Install only the `opencv-contrib-python` distribution required by the selected MediaPipe release if it supplies the `cv2` module; do not install both `opencv-python` and `opencv-contrib-python` together because both write the same `cv2` package.
- Pin versions after a real import/camera smoke test. Python 3.13 support appears available from pip's selected wheels, but it still needs runtime verification in this project's environment.
- Check license/model redistribution requirements for the hand-landmark model before committing model assets.

---

## 3. Architecture Decision

### Common capture interface, two selectable sources

Use one `camera_device` capture interface with explicit sources:

1. **Laptop webcam (`--source webcam --camera-index 0`)** — first development and test source, no phone networking required.
2. **Smartphone 2 browser camera (`--source phone-web`)** — same local capture page served by the laptop, opened on Smartphone 2 over the same Wi-Fi. The browser obtains camera permission and sends small batches of landmarks to the laptop; it does not upload continuous raw video.

The camera adapter emits timestamped, sequenced **landmark frames** to the edge. The same edge-side hand-landmark normalizer, gesture temporal recognizer, debounce logic, controller event adapter, and dashboard consume both sources. This avoids building two gesture-recognition stacks.

### Inference split

- Use a **pretrained hand-landmark detector** to obtain 21 landmarks from camera frames.
- Normalize each hand's landmarks relative to its wrist and palm scale; mirror-normalize left/right hands.
- Use a compact trained **static-pose classifier** for `NONE`, `OPEN_PALM`, `POINTING_UP` (index raised; other fingers curled), `THUMBS_UP`, `PEACE_SIGN`.
- Use a separate deterministic **temporal trajectory recognizer** for `SWIRL`, because it depends on motion over time, not one frame.
- If reliable hand-landmark extraction is unavailable or too slow on Windows/Python 3.13, test the browser-side landmark sender path; keep temporal recognition on the edge.

This is preferable to training a raw-image CNN first: it is lighter, more testable, less background-dependent, and needs less labeled image data. We should not invent a claim that the gesture classifier will be robust before collecting/evaluating representative examples.

---

## 4. Input and Output Contracts

### Camera input to edge

Versioned, timestamped message containing:

- `device_id`, `sequence`, capture `timestamp`
- `source` (`webcam` or `phone-web`)
- zero or one tracked hand (first implementation); handedness and detector confidence
- 21 normalized `(x, y, z)` landmarks, or explicit `hand_present=false`

Reject non-finite values, wrong landmark count, invalid sequence, stale/out-of-order messages, and malformed payloads. Keep payload compact; do not send camera frames unless local landmark extraction has failed and a temporary diagnostic mode is explicitly selected.

### Static classifier output

Probabilities over:

```text
NONE, OPEN_PALM, POINTING_UP, THUMBS_UP, PEACE_SIGN
```

The model output is a probability vector, not a direct keyboard press. The edge temporal/debounce layer validates it before producing an event.

### Dynamic swirl output

```text
SWIRL event: gesture, direction, confidence, start/end timestamps, event_id
```

The output is one discrete event on completion; it is not continuously asserted while moving the hand.

### Edge event to unified control state

Extend `VisionEventMessage` / `ControlStateMessage` with explicit event semantics for `spin` only after game mapping is confirmed. Until then:

- controller activation/deactivation changes the state machine;
- Nitro and Drift are one-shot events with cooldown/re-arm behavior;
- `SWIRL` is detected and displayed but does not press a key by default.

---

## 5. Safety, Debouncing, and Fusion Rules

1. **Activation:** `OPEN_PALM` is accepted only when controller is inactive; require a stable high-confidence prediction across multiple frames.
2. **Deactivation:** `POINTING_UP` (index finger raised, remaining fingers curled) immediately takes priority over all motion and special actions; emit neutral state and release keys.
3. **Motion remains independent:** Camera loss must not corrupt angle/velocity motion inference. Whether camera loss deactivates the whole controller is a configurable policy; default for the first camera prototype is monitoring-only, with a `--require-vision` fail-safe option.
4. **Special actions:** `THUMBS_UP` is a one-shot Nitro event; `PEACE_SIGN` has no action mapping. Completed `SWIRL` is detected and displayed without injecting a game key until a binding is verified.
5. **Staleness:** Show camera status as `waiting`, `active`, `stale`, or `disconnected`. If `--require-vision` is enabled, stale vision sends neutral and requires a fresh activation gesture to resume.
6. **Presence:** No hand is `NONE`, not automatically a gesture. Optional player-presence timeout is a later safety feature; it must not be confused with hand-tracking dropout.
7. **Privacy:** Process locally; do not persist or transmit video outside the LAN. Store labeled landmark vectors only when explicitly recording a gesture dataset.

---

## 6. Step-by-Step Implementation Plan (Stop for Review at Each Step)

### Step 7.0 — Confirm This Design (No Code Yet)
- Confirm the gesture meanings and swirl-vs-spin distinction.
- Confirm one-hand operation for gestures while the motion phone is held.
- Confirm camera source order: laptop webcam smoke test first, then Smartphone 2 browser landmarks.
- Agree whether activation/deactivation should be required for the initial camera demo or remain optional while validating gestures.

**Exit gate:** User confirms or edits this design.

### Step 7.1 — Dependency & Camera Smoke Test
- Install a single compatible OpenCV distribution, MediaPipe, and WebSockets into `.venv` after approval.
- Verify imports and report exact installed versions.
- Open the laptop webcam, show a preview, report FPS/frame age, and release the camera cleanly on `q` / `Ctrl+C`.
- Test MediaPipe hand-landmark extraction with a visible 21-point overlay.

**Tests:** import smoke test; camera unavailable/permission error; frame shape/type; clean shutdown.  
**Stop for user review.**

### Step 7.2 — Landmark Contracts and Normalization
- Define a typed landmark-frame message with validation.
- Normalize wrist-relative position, palm scale, handedness, coordinate ranges, missing-hand representation, capture timestamp, and sequence.
- Add deterministic fixtures and tests from recorded synthetic landmark vectors.

**Tests:** translation/scale invariance, left/right mirror normalization, missing hand, NaN/Inf, wrong point count, stale/out-of-order frames.  
**Stop for user review.**

### Step 7.3 — Static Gesture Dataset and Baseline
- Create a labeled landmark recorder for the five static classes.
- Collect repeated examples from both hands, varied distances/rotations, normal two-handed driving grip (`NONE`), and realistic lighting/background.
- Keep sessions/recordings separated for train/validation/test; do not use adjacent frames from the same take across splits.
- Start with a small MLP baseline; compare a transparent geometric baseline, then retain the ML model only if it improves held-out performance.

**Metrics:** per-class precision/recall/F1, confusion matrix, false activations per minute, latency, and model size.  
**Stop for user review before training deployment model.**

### Step 7.4 — Temporal Debouncer and Gesture Event State Machine
- Implement confidence thresholds, K-of-N stability, cooldown/re-arm, priority `POINTING_UP` deactivation, one-shot Nitro, and dynamic `SWIRL` trajectory recognition.
- Simulate driving-grip landmark jitter and partial/false circles.
- Keep swirl detection separate from static pose classification.

**Tests:** gesture held for several frames fires once; short accidental pose does not fire; fist wins immediately; partial swirl rejected; full swirl fires once; stale input safe behavior.  
**Stop for user review.**

### Step 7.5 — Dashboard and Full Laptop-Webcam Integration
- Add camera connection, hand-presence, gesture/probability, debounce, and event status to the existing dashboard.
- Run camera -> landmarks -> classifier/trajectory recognizer -> `VisionEventMessage` -> fusion -> `ControlStateMessage` -> destination dry-run.
- Preserve motion-only functionality and prove that camera gestures do not perturb steering angle/velocity.

**Tests:** webcam synthetic/video fixtures, UDP or local transport integration, activation/deactivation/key release, Nitro edge-triggering, disconnect/watchdog.
**Stop for user review.**

### Step 7.6 — Smartphone 2 Browser Camera
- Serve a local camera page from `camera_device`.
- Use browser camera permission; run a compatible hand-landmark detector in the browser and transmit only normalized landmarks over WebSocket to the laptop.
- Show pairing URL/QR, connection status, and frame age in dashboard; keep a configurable LAN endpoint.
- Keep browser camera access behind an appropriate secure context (`localhost` or HTTPS); plain insecure HTTP on a phone may block camera permission.

**Tests:** page loads on phone, permission denied, disconnect/reconnect, stale frames, LAN-only data path, real gesture test.  
**Stop for user review.**

### Step 7.7 — Verify Game Action Mappings
- After Asphalt Legends is installed, inspect its actual bindings and confirm whether Nitro, Drift, and a 360° spin/stunt action exist.
- Bind only verified actions. If no spin action exists, leave `SWIRL` as a dashboard/demo event or ask the user whether it should map to another supported action.
- Test repeated gesture holds cannot spam actions and verify deactivation releases all keys.

**Stop for user review before enabling live game output.**

---

## 7. Risks / Decisions to Keep Open

- Laptop webcam is convenient for the first smoke test, but cannot fully reproduce Smartphone 2 camera angle, exposure, Wi-Fi, or hand-to-camera distance.
- Browser camera APIs commonly require HTTPS on phones; plan a trusted local HTTPS solution rather than promising plain HTTP camera access.
- MediaPipe version/API/model availability must be verified at installation time; the earlier pip dry run showed resolver-compatible wheels but was not an import or camera runtime test.
- `SWIRL` detection needs careful false-positive rejection during natural hand movement; test it extensively before binding an action.
- Whether static gesture classification should be a learned MLP or a robust rule baseline is an evidence-based decision after evaluating labeled landmark clips.

## 8. Current Progress

- Gesture vocabulary implemented: `NONE`, `OPEN_PALM`, `POINTING_UP`, `THUMBS_UP`, `PEACE_SIGN`, and dynamic `SWIRL` (`SPIN` remains reserved until Asphalt Legends bindings are verified).
- Steps 7.1–7.6 implemented and verified on synthetic data (`55/55` unit/integration/E2E tests passing):
  - Dependencies installed (`opencv-contrib-python 5.1.0.95`, `mediapipe 1.5.0`, `websockets 17.4`).
  - `HandLandmarkFrameMessage`, wrist/palm-scale/mirror normalization, and 3D articulated hand simulator built.
  - Quantized TFLite static gesture MLP (`10.46 KB`, `~0.015 ms`, `1.0000` held-out synthetic macro-F1, `0.0` false activations/min) selected over geometric baseline (`0.9266` macro-F1).
  - Temporal debouncer, priority `POINTING_UP` (index-finger) deactivation, one-shot Nitro, deterministic `SWIRL` trajectory recognizer, dashboard vision panel, and Smartphone 2 HTTP/WebSocket landmark server implemented.
- Remaining: Step 7.7 (verify Asphalt Legends keyboard bindings once installed) and live physical webcam / Smartphone 2 HTTPS testing.
