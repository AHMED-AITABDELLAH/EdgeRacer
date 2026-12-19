# EdgeRacer

**EdgeRacer: A Multimodal Smartphone-Based Racing Control System Using Edge Computing**

Rebuilt cleanly around the distributed Fog & Edge Computing architecture defined in `Smartphone Motion-Controlled Racing Game Proposal.pdf`.

## Architecture

- `iot_device/` — Smartphone 1 motion acquisition (phyphox MQTT + CSV replay) and transmission.
- `camera_device/` — Smartphone 2 camera/landmark client (`webcam`, `phone-web` browser WebSocket, and `synthetic` replay).
- `edge_node/` — Edge processing node: stream alignment, calibration, ML motion & vision inference, temporal debouncing, `SWIRL` trajectory recognition, controller state machine, and monitoring dashboard.
- `destination/` — Game host receiver: maps unified control states to PC keyboard inputs with safe key-release watchdogs.
- `ml/` — Physics-grounded synthetic + real-calibrated dataset generation, training, evaluation, and model optimization/quantization.
- `shared/` — Shared configuration, message schemas, and protocol specification.
- `tests/` — Automated unit and integration tests.
- `docs/` — Architecture notes, sensor mapping, and evaluation reports.
- `run_edgeracer.py` — One-command launcher for Mosquitto, `iot_device`, `camera_device`, `edge_node`, `destination`, and the live dashboard.

## Quick Start (One Command)

```powershell
# Live phone mode (WASD + Dashboard + auto-detected LAN IP)
.venv\Scripts\python.exe run_edgeracer.py

# Arrow-key games
.venv\Scripts\python.exe run_edgeracer.py --arrows

# Safe dry-run replay of a recorded clip (no phone needed)
.venv\Scripts\python.exe run_edgeracer.py --replay ml\datasets\raw\real\left_pull_20261210_170804_917510.csv --dry-run

# Multimodal dry-run replay (motion clip + synthetic vision gestures + --require-vision)
.venv\Scripts\python.exe run_edgeracer.py --replay ml\datasets\raw\real\left_pull_20261210_170804_917510.csv --vision-source synthetic --require-vision --dry-run
```

See `PROGRESS.md` for current build status, test results, and next steps.
