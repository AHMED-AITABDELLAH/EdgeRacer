# EdgeRacer Rebuild Progress

> Tracks every rebuild step, what is working, what failed or was fixed, and verification results.

## Current Focus
**Phase A (Motion & Smooth Steering AI):** Build a clean, modular, thoroughly tested motion-to-steering/longitudinal pipeline using real phyphox data + physics-grounded AI before adding the camera modality and Asphalt Legends live bindings.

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
- **Status:** In Progress

### Step 3 — Smart Physics-Grounded Steering & Longitudinal AI (`ml/`)
- **Status:** Pending

### Step 4 — Edge Node & Destination Controller (`edge_node/`, `destination/`)
- **Status:** Pending

### Step 5 — End-to-End Replay & Smoothness Verification
- **Status:** Pending

### Step 6 — Camera Modality & Asphalt Legends Live Integration
- **Status:** Deferred (per user request: after steering AI is perfected and game is installed)
