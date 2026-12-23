# Camera Device (Smartphone 2 / Webcam / Synthetic Vision Client)

Implements Smartphone 2 camera acquisition and hand-landmark streaming for EdgeRacer (`NONE`, `OPEN_PALM`, `POINTING_UP` (index finger raised), `THUMBS_UP`, `PEACE_SIGN`, and dynamic `SWIRL`).

## Sources

- `--source synthetic` — Streams deterministic 3D articulated synthetic hand landmarks (or recorded CSV clips) to `edge_node` (`127.0.0.1:5557`).
- `--source webcam` — Captures frames from the laptop webcam via OpenCV and extracts 21 hand landmarks via MediaPipe `HandLandmarker`.
- `--source phone-web` — Serves a local HTTP/HTTPS + WebSocket capture page for Smartphone 2 over LAN, transmitting compact landmark batches (never raw video) to `edge_node`.

## Quick Commands

```powershell
# Verify OpenCV, MediaPipe, and WebSockets imports
.venv\Scripts\python.exe -m camera_device.camera_client.sender --smoke-test

# Stream synthetic continuous gesture session (OPEN_PALM, THUMBS_UP, PEACE_SIGN, SWIRL, POINTING_UP deactivation)
.venv\Scripts\python.exe -m camera_device.camera_client.sender --source synthetic

# Start Smartphone 2 browser camera server
.venv\Scripts\python.exe -m camera_device.camera_client.sender --source phone-web

# Record a labeled synthetic landmark clip
.venv\Scripts\python.exe -m camera_device.camera_client.recorder --label OPEN_PALM --source synthetic --duration 2.0
```
